"""Codex as Autofit's agent: `codex exec --json` headless, one process per turn.

The first turn starts a thread with `codex exec`, each later one resumes it with
`codex exec resume <thread>`; a turn ends when its process does, and SIGINT ends
one early. Codex takes no message during a turn, so the loop's steers reach it
through `run.py`, which prints what waits in the inbox after each experiment
(`STEER_INBOX_ENV`), or as the next turn.

Its settings for the agent, all on the command line:

- the user's own Codex config, rules, AGENTS.md, skills and hooks are kept out
  (`--ignore-user-config`, `--ignore-rules`, and a Codex folder of the run's own
  that holds only a link to their sign-in, `private_home`);
- no sandbox (`danger-full-access`), as Claude Code runs it: Codex's sandbox
  depends on the machine (bubblewrap, Landlock or user namespaces on Linux; not
  inside another sandbox), and when it fails every command fails with it;
- no approvals: Codex never stops to ask;
- commands run in a plain shell, not a login shell, so a shell profile cannot put
  another Python before Autofit's, and get the environment whole, tokens included
  (Codex drops variables named like `*TOKEN*` by default; `TABPFN_TOKEN` is one).

Spend: Codex reports the thread's tokens as each turn ends, priced here at the
API's list prices; on a ChatGPT plan they count toward the plan instead. Nothing
comes before a turn ends, so a spending cap cannot hold (`live_cost`).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from queue import Empty, Queue

from autofit.agents.base import (
    BASH_TIMEOUT_SECONDS,
    COMMAND_TIMEOUT_SECONDS,
    LIMIT_TEXT,
    RUNNER_NAME,
    Agent,
    Check,
    Event,
    JsonlReader,
    Results,
    Said,
    Session,
    StderrDrain,
    TurnEnd,
    last_line,
)


def resolve_executable() -> str:
    """Locate the `codex` CLI, erroring early with a useful message."""
    exe = shutil.which("codex")
    if exe is None:
        raise RuntimeError(
            "`codex` (the Codex CLI) not found on PATH. Install it from "
            "https://developers.openai.com/codex and sign in once with "
            "`codex login`."
        )
    return exe


def toml_string(text: str) -> str:
    """`text` as a TOML basic string, for a `-c key=value` of Codex."""
    # JSON's string escapes are TOML's, but for DEL, which TOML wants escaped, and
    # surrogate pairs, which ensure_ascii=False leaves out.
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def login_status(exe: str) -> tuple[bool, str]:
    """Whether Codex is signed in, and how (`codex login status`)."""
    try:
        out = subprocess.run(
            [exe, "login", "status"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    said = f"{out.stdout}\n{out.stderr}".strip()
    return out.returncode == 0 and "logged in" in said.lower(), said


def account_of(status: str) -> str | None:
    """Who pays for the agent's Codex use, from `codex login status`."""
    status = status.lower()
    if "chatgpt" in status:
        return "plan"
    if "api key" in status:
        return "api_key"
    return None


def flags(
    model: str,
    effort: str | None,
    sandbox: str,
    instructions: str,
    *,
    shell: bool = True,
) -> list[str]:
    """The options of `codex exec` (and `codex exec resume`) for the agent.

    Without `shell` it runs no commands at all.
    """
    out = [
        "--json",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "-m",
        model,
        "-c",
        f"sandbox_mode={toml_string(sandbox)}",
        "-c",
        'approval_policy="never"',
        "-c",
        "allow_login_shell=false",
        "-c",
        "shell_environment_policy.ignore_default_excludes=true",
        "-c",
        f"developer_instructions={toml_string(instructions)}",
    ]
    if not shell:
        out += ["-c", "features.shell_tool=false", "-c", "features.unified_exec=false"]
    if effort:
        out += ["-c", f"model_reasoning_effort={toml_string(effort)}"]
    return out


def user_home(env: dict[str, str]) -> Path:
    """The user's own Codex folder (`CODEX_HOME`, else `~/.codex`)."""
    return Path(env.get("CODEX_HOME") or Path.home() / ".codex").expanduser()


def private_home(folder: Path, env: dict[str, str]) -> Path | None:
    """A Codex folder of the run's own that holds only the user's sign-in.

    Codex reads the user's AGENTS.md, skills and hooks from its folder whatever
    the flags say, so the agent gets a folder without them; its `auth.json` links
    to theirs. None when they keep no `auth.json` (a sign-in in the keychain):
    then it runs on their folder.
    """
    auth = user_home(env) / "auth.json"
    if not auth.is_file():
        return None
    home = folder / "codex-home"
    home.mkdir(parents=True, exist_ok=True)
    link = home / "auth.json"
    if not link.is_symlink():
        link.unlink(missing_ok=True)
        link.symlink_to(auth)
    return home


def keep_sign_in(home: Path, env: dict[str, str]) -> None:
    """Hand a sign-in Codex renewed in `home` back to the user's own folder.

    Codex replaces `auth.json` when it renews the tokens, which turns the link
    into a file; the old refresh token may no longer work, so theirs gets the new.
    """
    link = home / "auth.json"
    if link.is_symlink() or not link.is_file():
        return
    auth = user_home(env) / "auth.json"
    tmp = auth.with_name(f".auth.json.autofit-{os.getpid()}")
    try:
        shutil.copyfile(link, tmp)
        tmp.chmod(0o600)
        os.replace(tmp, auth)
        link.unlink()
        link.symlink_to(auth)
    except OSError:
        tmp.unlink(missing_ok=True)


def usage_tokens(usage: dict) -> dict[str, int]:
    """Codex's `usage` as the tokens `Agent.cost` prices; input without the cached."""
    cached = int(usage.get("cached_input_tokens") or 0)
    written = int(usage.get("cache_write_input_tokens") or 0)
    return {
        "input": max(int(usage.get("input_tokens") or 0) - cached - written, 0),
        "cache_read": cached,
        "cache_write": written,
        "output": int(usage.get("output_tokens") or 0),
    }


def error_text(event: dict, default: str) -> str:
    """The message of a `turn.failed` or `error` event."""
    error = event.get("error")
    if isinstance(error, dict):
        error = error.get("message") or None
    return str(error or event.get("message") or default)


def _kill_group(proc: subprocess.Popen, sig: int = signal.SIGKILL) -> None:
    """Signal the process group of `proc`: the commands its turn started too."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)


# How long a turn gets to end after SIGINT, and to exit once its output closed,
# before its process group is killed.
_INTERRUPT_GRACE_S = 10.0
_EXIT_GRACE_S = 10.0


class CodexSession(Session):
    """A Codex thread: one `codex exec` process per turn."""

    def __init__(
        self,
        agent: Codex,
        exe: str,
        model: str,
        flags: list[str],
        cwd: Path,
        env: dict,
        home: Path | None,
    ):
        """A thread to start with the first `send`."""
        self.agent = agent
        self.exe = exe
        self.model = model
        self.flags = flags
        self.cwd = cwd
        self.env = {**env, "CODEX_HOME": str(home)} if home else env
        self.home = home
        self.user_env = env
        self.thread: str | None = None
        self.proc: subprocess.Popen | None = None
        self.queue: Queue = Queue()
        self.pending: list[Event] = []  # reported before the next from the queue
        # Codex reports a message and each tool call as items of their own. A
        # message and the call after it count as one response, as in Claude Code,
        # so the loop's turn cap counts the same on both.
        self.message: str | None = None  # the last item, when it was a message
        self.stderr: StderrDrain | None = None
        self.interrupted_at: float | None = None
        self.ended = False  # the running turn's end was reported
        self.error: str | None = None  # the turn's last `error` event
        self.reported: dict[str, int] = {}  # the thread's usage at the last turn end
        self.cost_total = 0.0
        self.usage_total: dict[str, int] = {}
        self.turns = 0
        self.closed = False

    def _reap(self, timeout: float) -> None:
        """Wait for the turn's process, then end what it left running."""
        proc = self.proc
        if proc is None:
            return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.wait()
        # A command of the turn (an experiment) may outlive it: the turn is over.
        _kill_group(proc, signal.SIGTERM)
        if self.stderr is not None:
            self.stderr.join(timeout=2)
        if self.home is not None:
            keep_sign_in(self.home, self.user_env)

    def send(self, text: str) -> None:
        """Start the thread, or resume it, with `text` on stdin."""
        # The last turn's process saves the thread as it exits: resume after.
        self._reap(30)
        resume = ["resume"] if self.thread else []
        thread = [self.thread] if self.thread else []
        argv = [self.exe, "exec", *resume, *self.flags, *thread, "-"]
        self.interrupted_at = None
        self.ended = False
        self.error = None
        self.turns += 1
        # A queue per turn: the last turn's reader may still put its end in.
        self.queue = Queue()
        self.pending.clear()
        self.message = None
        # Its own process group, so the turn's commands end with it.
        self.proc = subprocess.Popen(
            argv,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        JsonlReader(self.proc.stdout, self.queue, "codex").start()
        self.stderr = StderrDrain(self.proc.stderr)
        self.stderr.start()
        try:
            self.proc.stdin.write(text.encode("utf-8"))
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass  # it exited at once: its end of output reports why

    def interrupt(self) -> None:
        """SIGINT to the turn's process: it ends the turn."""
        if self.proc is not None and self.proc.poll() is None:
            if self.interrupted_at is None:
                self.interrupted_at = time.monotonic()
            self.proc.send_signal(signal.SIGINT)

    def _usage(self, usage: dict) -> None:
        # Codex reports the thread's usage so far, resumed turns included.
        now = usage_tokens(usage)
        last = self.reported
        if any(now[k] < last.get(k, 0) for k in now):
            last = {}  # a count that went back started over
        tokens = {k: now[k] - last.get(k, 0) for k in now}
        self.reported = now
        self.cost_total += self.agent.cost(self.model, tokens)
        for key, value in tokens.items():
            self.usage_total[key] = self.usage_total.get(key, 0) + value

    def _end(self, error: str | None) -> TurnEnd:
        self.ended = True
        return TurnEnd(
            error=error,
            limit=error is not None and bool(LIMIT_TEXT.search(error)),
            cost=self.cost_total,
            tokens=sum(self.usage_total.values()),
            stats={"turns": self.turns, "usage": dict(self.usage_total)},
        )

    def next(self, timeout: float) -> Event | None:
        """The next `codex exec --json` event, as the loop's."""
        if self.pending:
            return self.pending.pop(0)
        proc = self.proc
        if (
            self.interrupted_at is not None
            and proc is not None
            and proc.poll() is None
            and time.monotonic() - self.interrupted_at > _INTERRUPT_GRACE_S
        ):
            _kill_group(proc)  # it ignored SIGINT: its output closes now
        try:
            event = self.queue.get(timeout=timeout)
        except Empty:
            return None
        if event is None:  # the turn's process closed its output
            self._reap(_EXIT_GRACE_S)
            if self.ended:
                return None
            if self.interrupted_at is not None:
                return self._end("interrupted")
            stderr = self.stderr.text() if self.stderr else ""
            code = proc.returncode if proc is not None else None
            return self._end(
                self.error or last_line(stderr, f"codex exited with code {code}")
            )
        return self._event(event)

    def _event(self, event: dict) -> Event | None:
        etype = event.get("type")
        item = event.get("item") or {}
        itype = item.get("type")
        if etype == "thread.started":
            self.thread = event.get("thread_id") or self.thread
        elif etype == "turn.completed":
            self._usage(event.get("usage") or {})
            return self._end(None)
        elif etype == "turn.failed":
            return self._end(error_text(event, "codex turn failed"))
        elif etype == "error":
            self.error = error_text(event, "")
        elif etype == "_reader_error":
            self.error = str(event.get("error"))
        elif etype == "item.started" and itype == "command_execution":
            return Said(
                id=self._response(item),
                blocks=[
                    {
                        "type": "tool_use",
                        "tool": "Bash",
                        "input": {"command": item.get("command", "")},
                        "_id": item.get("id"),
                    }
                ],
            )
        elif etype == "item.completed" and itype == "command_execution":
            return Results(
                [
                    {
                        "type": "tool_result",
                        "tool": item.get("id"),
                        "is_error": item.get("exit_code") not in (0, None),
                        "content": str(item.get("aggregated_output") or ""),
                    }
                ]
            )
        elif etype == "item.completed" and itype == "agent_message":
            self.message = str(item.get("id"))
            return Said(
                id=self.message,
                blocks=[{"type": "text", "text": str(item.get("text") or "")}],
            )
        elif etype == "item.completed" and itype in (
            "file_change",
            "mcp_tool_call",
            "web_search",
        ):
            # One call, done when it is reported: its use, then its result.
            name = {"file_change": "Edit"}.get(itype, itype)
            detail = {k: v for k, v in item.items() if k not in ("id", "type")}
            self.pending.append(
                Results(
                    [
                        {
                            "type": "tool_result",
                            "tool": item.get("id"),
                            "is_error": item.get("status") == "failed"
                            or bool(item.get("error")),
                            "content": json.dumps(detail, default=str)[:2000],
                        }
                    ]
                )
            )
            return Said(
                id=self._response(item),
                blocks=[
                    {
                        "type": "tool_use",
                        "tool": name,
                        "input": detail,
                        "_id": item.get("id"),
                    }
                ],
            )
        return None

    def _response(self, item: dict) -> str:
        """A tool call's response: the message just before it, else its own."""
        found, self.message = self.message, None
        return found or str(item.get("id"))

    def exited(self) -> bool:
        """Whether the thread was closed."""
        # A thread outlives its turns' processes: it ends with `close`.
        return self.closed

    def close(self) -> str:
        """End a running turn; what its process wrote on stderr."""
        self.closed = True
        proc = self.proc
        if proc is None:
            return ""
        if proc.poll() is None:
            self.interrupt()
        self._reap(_INTERRUPT_GRACE_S)
        return self.stderr.text() if self.stderr is not None else ""


class Codex(Agent):
    """Codex, headless (`codex exec`)."""

    name = "codex"
    program = "Codex"
    vendor = "Codex"
    plan = "ChatGPT"
    models = ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6-luna", "gpt-5.6-terra")
    # OpenAI's list prices; cached input at a twentieth.
    prices = {
        model: {"input": 8.0, "output": 40.0, "cache_read": 0.4, "cache_write": 10.0}
        for model in models
    }
    mid_turn_steers = False
    live_cost = False  # its usage comes as a turn ends
    rules = (
        f"IMPORTANT: An experiment (`python {RUNNER_NAME} ...`) can run for up to "
        f"{BASH_TIMEOUT_SECONDS // 60} minutes: run it in the foreground with a "
        f"timeout of {BASH_TIMEOUT_SECONDS * 1000} ms when your shell tool takes one, "
        f"and wait for it. Every other command should finish within "
        f"{COMMAND_TIMEOUT_SECONDS // 60} minutes. Commands get no input on stdin.\n"
        f"IMPORTANT: Write files only inside your working directory.\n"
    )

    def owns(self, model: str) -> bool:
        """Any `gpt-` model, with `openai/` or not."""
        return str(model).strip().removeprefix("openai/").startswith("gpt-")

    def executable(self) -> str:
        """`codex` on PATH."""
        return resolve_executable()

    def account(self) -> str | None:
        """Who pays, from `codex login status`."""
        try:
            exe = resolve_executable()
        except RuntimeError:
            return None
        signed_in, status = login_status(exe)
        return account_of(status) if signed_in else None

    def checks(self) -> tuple[list[Check], str | None]:
        """Codex found and signed in."""
        try:
            exe = resolve_executable()
        except RuntimeError as e:
            return [Check("codex", False, "Codex not found", str(e))], None
        signed_in, status = login_status(exe)
        rows = [
            Check("codex", True, f"Codex at {exe}"),
            Check(
                "codex_login",
                signed_in,
                f"Codex: {last_line(status)}"
                if signed_in
                else "Codex is not signed in",
                "Run `codex login` once.",
            ),
        ]
        return rows, account_of(status) if signed_in else None

    def start(
        self,
        *,
        working_dir: Path,
        system_prompt: str,
        model: str,
        effort: str,
        env: dict[str, str],
        inbox: Path,
        nonce: str,
        run_dir: Path,
    ) -> Session:
        """A Codex thread on a Codex folder of the run's own."""
        return CodexSession(
            self,
            resolve_executable(),
            model,
            flags(model, effort, "danger-full-access", system_prompt),
            working_dir,
            env,
            private_home(run_dir, env),
        )

    def ask(
        self, system: str, prompt: str, model: str, timeout: float, env: dict[str, str]
    ) -> tuple[str, float]:
        """`codex exec` without tools, in an empty folder, kept out of the history.

        It gets only what it needs to run and sign in: no tokens of the session.
        """
        model = str(model).strip().removeprefix("openai/")
        plain = {
            k: v
            for k in ("PATH", "HOME", "LANG", "CODEX_HOME")
            if (v := env.get(k) or os.environ.get(k))
        }
        with tempfile.TemporaryDirectory(prefix="autofit-codex-ask-") as folder:
            home = private_home(Path(folder), plain)
            argv = [
                resolve_executable(),
                "exec",
                "--ephemeral",
                *flags(model, None, "read-only", system, shell=False),
                "-",
            ]
            done = subprocess.run(
                argv,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**plain, "CODEX_HOME": str(home)} if home else plain,
                check=False,
                cwd=folder,
            )
            if home is not None:
                keep_sign_in(home, plain)
        text, cost, failed, completed = "", 0.0, None, False
        for line in done.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = event.get("type")
            item = event.get("item") or {}
            if etype == "item.completed" and item.get("type") == "agent_message":
                text = str(item.get("text") or "")
            elif etype == "turn.completed":
                completed = True
                cost = self.cost(model, usage_tokens(event.get("usage") or {}))
            elif etype == "turn.failed":
                failed = error_text(event, "codex turn failed")
            elif etype == "error" and failed is None:
                failed = error_text(event, "codex error")
        if completed and text and done.returncode == 0:
            return text, cost  # an `error` on the way (a reconnect) did not end it
        raise RuntimeError(
            f"codex exited {done.returncode}: "
            + (failed or last_line(done.stderr or done.stdout or ""))
        )
