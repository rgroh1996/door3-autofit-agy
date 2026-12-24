"""Claude Code as Autofit's agent: `claude -p` headless, stream-json in and out.

One process holds the whole conversation: each user message on stdin starts a
turn, and an `interrupt` control request ends one. A PostToolUse hook
(`autofit/steer_hook.py`) hands the loop's steers to the agent after every tool
call, and a PreToolUse hook on Bash (`autofit/bash_hook.py`) gives each command an
empty stdin and a timeout. Spend: estimated from each response's usage while a turn
runs, replaced by Claude Code's own `total_cost_usd` at its end. The user's own
settings (hooks, plugins, CLAUDE.md, MCP servers) are kept out: `--setting-sources
""` and `--strict-mcp-config`. It runs on the user's Claude Code login, or
ANTHROPIC_API_KEY when set.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import time
from itertools import count
from pathlib import Path
from queue import Empty, Queue
from types import ModuleType

from autofit import bash_hook, steer_hook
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
    normalized,
)

# The oldest Claude Code Autofit is tested with (README), and the oldest that
# supports the agent's default model.
MIN_CLAUDE_CODE = (2, 1, 354)
UPDATE_CLAUDE_CODE = (
    f"Update Claude Code to {'.'.join(map(str, MIN_CLAUDE_CODE))} or newer (`claude "
    "update`) and restart it: older versions do not support the agent's default "
    "model. If the update stops at an older version, switch to the latest release "
    "channel first (in /config, or Homebrew's `claude-code@latest`)."
)

# The agent's tools: read, run, edit, write and search files.
TOOLS = ("Bash", "Read", "Edit", "Write", "Grep", "Glob")

# Claude Code's result when the account's own limit refused the turn: a plan's
# usage limit (session, weekly) or a spend cap (`api_error`), or an API key out of
# credit.
_LIMIT_ERRORS = ("usage_limit_reached", "model_requires_usage_credits")


def usage_limit(event: dict) -> bool:
    """Whether a failed turn's `result` says the Claude account hit its limit."""
    return event.get("api_error") in _LIMIT_ERRORS or bool(
        LIMIT_TEXT.search(str(event.get("result") or ""))
    )


def resolve_executable() -> str:
    """Locate the `claude` CLI, erroring early with a useful message."""
    exe = shutil.which("claude")
    if exe is None:
        raise RuntimeError(
            "`claude` (Claude Code) not found on PATH. Install it from "
            "https://claude.com/claude-code and log in once (or set "
            "ANTHROPIC_API_KEY)."
        )
    return exe


def auth(exe: str) -> dict:
    """`claude auth status --json`; {} when it does not answer."""
    try:
        out = subprocess.run(
            [exe, "auth", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
        found = json.loads(out.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {}
    return found if isinstance(found, dict) else {}


def account_of(found: dict) -> str | None:
    """Who pays for the agent's Claude use, from `auth`.

    `api_key` (Anthropic API, billed per token), `cloud` (Bedrock, Vertex or
    Foundry, billed by the cloud), `plan` (a claude.ai login: Pro, Max, Team,
    Enterprise, counted toward the plan's usage). None when it cannot tell (not
    logged in, or an `oauth_token`: a plan's token or a gateway's, which may bill
    per token).
    """
    if not found.get("loggedIn"):
        return None
    if found.get("apiProvider") not in (None, "firstParty"):
        return "cloud"
    return {"api_key": "api_key", "claude.ai": "plan"}.get(found.get("authMethod"))


def agent_env() -> dict[str, str]:
    """Claude Code's environment for the agent.

    An experiment runs in one foreground Bash call that can take the full
    `BASH_TIMEOUT_SECONDS` (Claude Code's default is 2 minutes, at most 10), and
    nothing may move to the background: Claude Code would otherwise move a
    timed-out command there instead of returning.
    """
    timeout_ms = str(BASH_TIMEOUT_SECONDS * 1000)
    return {
        "BASH_DEFAULT_TIMEOUT_MS": timeout_ms,
        "BASH_MAX_TIMEOUT_MS": timeout_ms,
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
    }


def hook_command(module: ModuleType, *args: str) -> str:
    """The shell command that runs a hook module by path, isolated.

    The hooks import nothing of Autofit, so they cost milliseconds on each of the
    agent's tool calls, not seconds.
    """
    script = str(Path(str(module.__file__)).resolve())
    return shlex.join([sys.executable, "-I", script, *args])


def settings(inbox: Path, nonce: str) -> dict:
    """Claude Code settings for the agent: its hooks and its environment."""
    steer = hook_command(steer_hook, str(inbox), nonce)
    bash = hook_command(bash_hook, RUNNER_NAME, str(COMMAND_TIMEOUT_SECONDS * 1000))
    return {
        "hooks": {
            "PreToolUse": [
                {"matcher": "Bash", "hooks": [{"type": "command", "command": bash}]}
            ],
            "PostToolUse": [
                {"matcher": "*", "hooks": [{"type": "command", "command": steer}]}
            ],
        },
        "env": agent_env(),
    }


def usage_tokens(usage: dict) -> int:
    """Every token of a Claude response's usage."""
    return sum(
        int(usage.get(k) or 0)
        for k in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    )


def said(block: dict) -> str:
    """What a block of the agent's message says to the user, or "".

    Short remarks between tool calls come as `text`. Longer ones come as progress
    updates: `thinking` blocks with text. The model's own reasoning is a `thinking`
    block too, but Claude Code leaves its text empty by default.
    """
    kind = block.get("type")
    return str(block.get(kind) or "") if kind in ("text", "thinking") else ""


def usage_cost(usage: dict) -> dict:
    """A Claude response's usage as the tokens `Agent.cost` prices.

    Cache writes are priced by how long they last: Claude Code writes for an hour
    or for 5 minutes, and `cache_creation` says how many tokens of each. Without
    that split they count as 5-minute ones.
    """
    written = usage.get("cache_creation_input_tokens") or 0
    split = usage.get("cache_creation") or {}
    hour = min(split.get("ephemeral_1h_input_tokens") or 0, written)
    return {
        "input": usage.get("input_tokens") or 0,
        "output": usage.get("output_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "cache_write": written - hour,
        "cache_write_1h": hour,
    }


def blocks(content: object) -> list[dict]:
    """A Claude message's content as conversation_log blocks.

    A progress update (`said`) is a text block, as the user reads it.
    """
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out: list[dict] = []
    for block in content if isinstance(content, list) else []:
        btype = block.get("type")
        if btype == "text" or said(block):
            out.append({"type": "text", "text": said(block)})
        elif btype == "tool_use":
            out.append(
                {
                    "type": "tool_use",
                    "tool": block.get("name"),
                    "input": block.get("input", {}),
                    "_id": block.get("id"),
                }
            )
        elif btype == "tool_result":
            inner = block.get("content")
            if isinstance(inner, list):
                inner = "".join(
                    p.get("text", "") for p in inner if p.get("type") == "text"
                )
            out.append(
                {
                    "type": "tool_result",
                    "tool": block.get("tool_use_id"),
                    "is_error": bool(block.get("is_error")),
                    "content": str(inner or ""),
                }
            )
    return out


class ClaudeSession(Session):
    """One `claude -p` process: the whole conversation."""

    def __init__(self, agent: Claude, argv: list[str], cwd: Path, env: dict) -> None:
        """Start `argv` in `cwd`."""
        self.agent = agent
        self.model = argv[argv.index("--model") + 1]
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.queue: Queue = Queue()
        JsonlReader(self.proc.stdout, self.queue, "claude").start()
        self.stderr = StderrDrain(self.proc.stderr)
        self.stderr.start()
        self.done = False
        self.reader_error: str | None = None
        self.unnamed = count()  # ids for responses that come without one

    def _write(self, message: dict) -> None:
        self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def send(self, text: str) -> None:
        """A user message on stdin: a turn of its own."""
        self._write({"type": "user", "message": {"role": "user", "content": text}})

    def interrupt(self) -> None:
        """An `interrupt` control request: a `result` ends the turn."""
        self._write(
            {
                "type": "control_request",
                "request_id": "interrupt",
                "request": {"subtype": "interrupt"},
            }
        )

    def next(self, timeout: float) -> Event | None:
        """The next stream-json event, as the loop's; None after `timeout` or at EOF.

        Events it does not report (system, control responses) are skipped, not
        returned as None: the loop takes None with the process gone as the end,
        and a result may still wait behind them.
        """
        deadline = time.monotonic() + timeout
        while True:
            try:
                event = self.queue.get(timeout=max(deadline - time.monotonic(), 0))
            except Empty:
                return None
            if event is None:
                self.done = True
                return None
            found = self._event(event)
            if found is not None:
                return found

    def _event(self, event: dict) -> Event | None:
        etype = event.get("type")
        if etype == "_reader_error":
            self.reader_error = event.get("error")
            return None
        if etype == "assistant":
            message = event.get("message") or {}
            usage = message.get("usage") or {}
            return Said(
                # Claude Code sends each block of a response as its own event,
                # each with the response's id and usage.
                id=str(message.get("id") or f"unnamed-{next(self.unnamed)}"),
                blocks=blocks(message.get("content") or []),
                cost=self.agent.cost(self.model, usage_cost(usage)),
                tokens=usage_tokens(usage),
            )
        if etype == "user":
            message = event.get("message") or {}
            results = [
                b for b in blocks(message.get("content")) if b["type"] == "tool_result"
            ]
            return Results(results)
        if etype == "result":
            error = None
            if event.get("is_error"):
                error = str(
                    event.get("result") or event.get("subtype") or "claude turn failed"
                )
            cost = event.get("total_cost_usd")
            return TurnEnd(
                error=error,
                limit=error is not None and usage_limit(event),
                cost=float(cost) if isinstance(cost, (int, float)) else None,
                stats={"turns": event.get("num_turns"), "usage": event.get("usage")},
            )
        return None  # control_response, system events

    def exited(self) -> bool:
        """Whether the process is gone (asked once `next` found nothing in time)."""
        return self.done or self.proc.poll() is not None

    def close(self) -> str:
        """Close stdin and wait for it, killing it after 10 s."""
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        killed = False
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            killed = True
        self.stderr.join(timeout=2)
        text = self.stderr.text()
        if self.reader_error:
            text = f"{self.reader_error}\n{text}".strip()
        if self.proc.returncode not in (0, None) and not killed:
            self.exit_problem = f"claude exited with code {self.proc.returncode}."
        return text


class Claude(Agent):
    """Claude Code, headless."""

    name = "claude"
    program = "Claude Code"
    vendor = "Claude"
    plan = "Claude"
    # The default first. `opus` and `fable` mean the first of their name
    # (`model_id`), so a newer one goes before an older one. A saved session keeps
    # its model while it is here, and continues on the default once it is not.
    models = ("claude-opus-5-6", "claude-fable-5-2", "claude-opus-5-5")
    prices = {
        "claude-opus-5-6": {
            "input": 4.0,
            "output": 20.0,
            "cache_read": 0.2,
            "cache_write": 5.0,
            "cache_write_1h": 8.0,
        },
        "claude-fable-5-2": {
            "input": 8.0,
            "output": 40.0,
            "cache_read": 0.2,
            "cache_write": 10.0,
            "cache_write_1h": 16.0,
        },
        "claude-opus-5-5": {
            "input": 4.0,
            "output": 20.0,
            "cache_read": 0.2,
            "cache_write": 5.0,
            "cache_write_1h": 8.0,
        },
    }
    # Fable costs twice as much per token as Opus.
    usd_per_experiment = {
        "claude-opus-5-6": (0.03, 0.10),
        "claude-fable-5-2": (0.06, 0.20),
        "claude-opus-5-5": (0.03, 0.10),
    }
    mid_turn_steers = True
    live_cost = True
    rules = (
        f"IMPORTANT: Commands get no input on stdin, and every command except "
        f"`python {RUNNER_NAME} ...` stops after {COMMAND_TIMEOUT_SECONDS // 60} "
        f"minutes.\n"
    )

    def owns(self, model: str) -> bool:
        """Any `claude-` model, with `anthropic/` or not."""
        return str(model).strip().removeprefix("anthropic/").startswith("claude-")

    def model_id(self, name: str) -> str | None:
        """Takes the id or a looser name: `opus`, `Fable 5.2`, with `claude-` or not."""
        name = normalized(name).removeprefix("anthropic/").removeprefix("claude-")
        for full in self.models:
            short = full.removeprefix("claude-")  # opus-5-6
            if name in (short, short.split("-")[0]):
                return full
        return None

    def executable(self) -> str:
        """`claude` on PATH."""
        return resolve_executable()

    def ready(self, model: str) -> None:
        """`claude` on PATH, and for the default model, recent enough for it.

        A session on an earlier model goes on with an older Claude Code. A version
        it cannot read passes.
        """
        from autofit.prerequisites import program_version

        exe = resolve_executable()
        version = program_version(exe) if model == self.models[0] else None
        if version is not None and version < MIN_CLAUDE_CODE:
            found = ".".join(map(str, version))
            raise RuntimeError(f"Claude Code {found} is too old. {UPDATE_CLAUDE_CODE}")

    def account(self) -> str | None:
        """Who pays, from `claude auth status`."""
        try:
            return account_of(auth(resolve_executable()))
        except RuntimeError:  # no Claude Code: the agent's start says so
            return None

    def checks(self) -> tuple[list[Check], str | None]:
        """Claude Code found, recent enough, and logged in."""
        from autofit.prerequisites import program_version

        try:
            exe = resolve_executable()
        except RuntimeError as e:
            return [Check("claude", False, "Claude Code not found", str(e))], None
        rows = [Check("claude", True, f"Claude Code at {exe}")]
        version = program_version(exe)
        # A version it cannot read passes: the check is for the known-old ones.
        rows.append(
            Check(
                "claude_version",
                version is None or version >= MIN_CLAUDE_CODE,
                f"Claude Code {'.'.join(map(str, version))}"
                if version
                else "Claude Code version unknown",
                UPDATE_CLAUDE_CODE,
            )
        )
        found = auth(exe)
        logged_in = bool(found.get("loggedIn"))
        rows.append(
            Check(
                "claude_login",
                logged_in,
                f"Claude Code logged in ({found.get('authMethod', 'unknown')})"
                if logged_in
                else "Claude Code is not logged in",
                "Run `claude auth login` once, or set ANTHROPIC_API_KEY.",
            )
        )
        return rows, account_of(found)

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
        """`claude -p` with stream-json, its hooks, and no settings of the user's."""
        argv = [
            resolve_executable(),
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--setting-sources",
            "",
            "--settings",
            json.dumps(settings(inbox, nonce)),
            "--strict-mcp-config",
            "--no-session-persistence",
            "--model",
            model,
            "--effort",
            effort,
            "--tools",
            ",".join(TOOLS),
            "--allowedTools",
            *TOOLS,
            "--permission-mode",
            "dontAsk",
            "--system-prompt",
            system_prompt,
        ]
        return ClaudeSession(self, argv, working_dir, {**env, **agent_env()})

    def ask(
        self, system: str, prompt: str, model: str, timeout: float, env: dict[str, str]
    ) -> tuple[str, float]:
        """`claude -p` without tools, settings, MCP servers or session of the user's."""
        argv = [
            resolve_executable(),
            "-p",
            "--output-format",
            "json",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--model",
            str(model).strip().removeprefix("anthropic/"),
            "--tools",
            "",
            "--system-prompt",
            system,
        ]
        done = subprocess.run(
            argv,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        try:
            out = json.loads(done.stdout)
        except json.JSONDecodeError:
            out = None
        if done.returncode != 0 or not isinstance(out, dict) or out.get("is_error"):
            raise RuntimeError(
                f"claude exited {done.returncode}: "
                + last_line(done.stderr or done.stdout or "")
            )
        return str(out.get("result") or ""), float(out.get("total_cost_usd") or 0.0)
