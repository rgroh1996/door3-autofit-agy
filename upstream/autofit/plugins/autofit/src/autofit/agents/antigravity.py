"""Antigravity CLI (`agy`) as Autofit's agent: headless `stream-json` in and out.

One `agy --no-server --input-format stream-json --output-format stream-json`
process holds the conversation across turns: each user message on stdin runs a
turn and ends with a `result` event. If a turn is ended early by `SIGINT`
(`interrupt`), `agy` records the `conversation_id` before exiting, and any later
turn resumes that conversation seamlessly with `--conversation <id>`.

Like Codex, Antigravity takes no message on stdin while a turn is running
(`control_request` ends the session), so mid-run steers reach it through
`run.py` (`STEER_INBOX_ENV`) after each experiment, or with the next turn.
Unlike Codex, `agy` reports per-step token usage on every `agent_response`
completion while a turn runs (`live_cost = True`), so a spending cap
(`max_cost_usd`) holds mid-turn.

Settings for the agent, all on the command line:

- `--no-server` runs an isolated embedded server rather than attaching to the
  user's shared interactive CLI server;
- `--dangerously-skip-permissions` and `--disable-slash-commands` run commands
  without interactive prompts or slash/skill expansion, matching Claude Code and
  Codex;
- `--settings` sets `toolPermission` and disables terminal sandbox containment
  for this session only (never saved to disk), so `python run.py ...` can reach
  the TabPFN API and write inside the working directory on any machine;
- `ask()` runs in an empty temporary directory with every tool category denied
  in `--settings` and session secrets (`TABPFN_TOKEN`) stripped.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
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
    normalized,
)

# Minimum Antigravity CLI version with headless stream-json and `agy usage`.
MIN_AGY = (1, 5, 22)
UPDATE_AGY = (
    f"Update Antigravity CLI to {'.'.join(map(str, MIN_AGY))} or newer (`agy update`)."
)

# Additional Gemini / Antigravity quota wording alongside base.LIMIT_TEXT.
_AGY_LIMIT_TEXT = re.compile(
    r"weekly limit|five[- ]hour limit|5[- ]hour limit|resource_exhausted|"
    r"ratelimitexceeded|model quota",
    re.IGNORECASE,
)

# `run_command` reports non-zero shell exit codes in its text output rather than
# in `tool_info.error`.
_NONZERO_EXIT = re.compile(r"^Command exited with code (?!0\b)\d+\.")

# Explicit effort suffixes on tiered `agy models` slugs.
_EFFORT_SUFFIXES = ("-low", "-medium", "-high", "-xhigh")

# Models that accept `--effort` and their maximum supported level in `agy`.
_MODEL_EFFORTS: dict[str, tuple[str, ...]] = {
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-helium": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
}

# Short nicknames `model_id` accepts in addition to full model ids.
_ALIASES: dict[str, str] = {
    "agy": "gemini-4-neon",
    "gemini": "gemini-4-neon",
    "neon": "gemini-4-neon",
    "gemini-neon": "gemini-4-neon",
    "carbon": "gemini-4-carbon",
    "gemini-carbon": "gemini-4-carbon",
    "helium": "gemini-helium",
    "hydrogen": "gemini-4-hydrogen",
    "gemini-hydrogen": "gemini-4-hydrogen",
    "orchestrator": "gemini-pro-orchestrator-neon",
    "orchestrator-neon": "gemini-pro-orchestrator-neon",
    "orchestrator-carbon": "gemini-pro-orchestrator",
}

_INTERRUPT_GRACE_S = 10.0
_EXIT_GRACE_S = 10.0


def resolve_executable() -> str:
    """Locate the `agy` CLI on PATH, erroring early with install instructions."""
    exe = shutil.which("agy")
    if exe is None:
        raise RuntimeError(
            "`agy` (the Antigravity CLI) not found on PATH. Install it from "
            "https://antigravity.google/docs/install and sign in once with "
            "`agy login` (or set GEMINI_API_KEY)."
        )
    return exe


def strip_prefix(model: str) -> str:
    """`model` without a leading `google/` or `antigravity/` provider prefix."""
    text = str(model).strip()
    for prefix in ("google/", "antigravity/"):
        text = text.removeprefix(prefix)
    return text


def effective_effort(model: str, effort: str | None) -> str | None:
    """The `--effort` flag value `agy` accepts for `model`, or None to omit it.

    Orchestrator slugs and pre-tiered slugs (`gemini-4-carbon-high`) reject
    `--effort`; `gemini-4-carbon` caps at `high`, and `gemini-4-neon` /
    `gemini-helium` / `gemini-4-hydrogen` cap `max` at `xhigh`.
    """
    if not effort:
        return None
    clean = strip_prefix(model).lower()
    if "orchestrator" in clean or clean.endswith(_EFFORT_SUFFIXES):
        return None
    level = effort.strip().lower()
    allowed = _MODEL_EFFORTS.get(clean)
    if allowed is None:
        return None if level == "max" else level
    if level in allowed:
        return level
    if level in ("xhigh", "max"):
        return allowed[-1]
    return allowed[0]


def session_settings(*, allow_tools: bool = True) -> dict:
    """Session-only `--settings` JSON for `agy` (never saved to disk)."""
    if allow_tools:
        return {
            "toolPermission": "always-proceed",
            "enableTerminalSandbox": False,
            "allowNonWorkspaceAccess": False,
            "notifications": False,
            "showTips": False,
            "showFeedbackSurvey": False,
        }
    return {
        "toolPermission": "strict",
        "enableTerminalSandbox": False,
        "notifications": False,
        "showTips": False,
        "showFeedbackSurvey": False,
        "permissions": {
            "deny": [
                "command(*)",
                "read_file(*)",
                "write_file(*)",
                "read_url(*)",
                "execute_url(*)",
                "download_url(*)",
                "mcp(*)",
            ]
        },
    }


def login_status(exe: str) -> tuple[bool, str]:
    """Whether Antigravity CLI is signed in, and how (`agy login --status`)."""
    try:
        out = subprocess.run(
            [exe, "login", "--status"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    said = f"{out.stdout}\n{out.stderr}".strip()
    lower = said.lower()
    signed_in = (
        out.returncode == 0
        and "not signed in" not in lower
        and "not logged in" not in lower
    )
    return signed_in, said


def account_of(status: str, env: MappingLike | None = None) -> str | None:
    """Who pays for Antigravity use: `api_key`, `cloud`, `plan`, or None."""
    env_map = os.environ if env is None else env
    if str(env_map.get("GEMINI_API_KEY") or "").strip():
        return "api_key"
    lower = status.lower()
    if "not signed in" in lower or "not logged in" in lower:
        return None
    if "api key" in lower or "gemini_api_key" in lower:
        return "api_key"
    if any(k in lower for k in ("google cloud", "gcp", "enterprise", "sso", "adc")):
        return "cloud"
    if "google oauth" in lower or "signed in" in lower:
        return "plan"
    return None


MappingLike = dict[str, str] | os._Environ[str]


def usage_cost(usage: dict) -> dict[str, int]:
    """`agy`'s `usage` as the token buckets `Agent.cost` prices.

    Empirically verified on `agy` 1.6+: `input_tokens` is already net uncached
    input tokens, `cache_read_tokens` is cached input tokens, and
    `output_tokens` already includes `thinking_tokens`.
    """
    return {
        "input": max(int(usage.get("input_tokens") or 0), 0),
        "cache_read": max(int(usage.get("cache_read_tokens") or 0), 0),
        "cache_write": 0,
        "output": max(int(usage.get("output_tokens") or 0), 0),
    }


def usage_tokens(usage: dict) -> int:
    """Total tokens processed in an `agy` step or turn, cache reads included."""
    buckets = usage_cost(usage)
    return sum(buckets.values())


def usage_limit(result: dict) -> bool:
    """Whether a failed turn's `result` says the account hit its usage limit."""
    text = str(result.get("error") or result.get("response") or "")
    return bool(LIMIT_TEXT.search(text) or _AGY_LIMIT_TEXT.search(text))


def normalize_tool(raw_name: str, params: object) -> tuple[str, dict]:
    """Map an `agy` tool step to Autofit's canonical conversation_log tool shape."""
    args = dict(params) if isinstance(params, dict) else {}
    lower = raw_name.strip().lower()
    if lower == "run_command":
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        rest = {k: v for k, v in args.items() if k not in ("CommandLine", "command")}
        return "Bash", {"command": cmd, **rest}
    if lower in ("view_file", "read_file"):
        path = str(args.get("Path") or args.get("AbsolutePath") or "")
        return "Read", {"file_path": path, **args}
    if lower in ("write_to_file", "write_file"):
        path = str(args.get("Path") or args.get("TargetFile") or "")
        return "Write", {"file_path": path, **args}
    if lower in (
        "replace_file_content",
        "multi_replace_file_content",
        "edit_file",
        "sed_file",
    ):
        path = str(args.get("Path") or args.get("TargetFile") or "")
        return "Edit", {"file_path": path, **args}
    if lower == "grep_search":
        return "Grep", args
    if lower in ("find_by_name", "list_dir"):
        return "Glob", args
    return raw_name or "tool", args


def is_nonzero_command_exit(raw_name: str, output: str) -> bool:
    """Whether `run_command` reported a non-zero exit code in its text output."""
    return raw_name.strip().lower() == "run_command" and bool(
        _NONZERO_EXIT.match(output.lstrip())
    )


def _kill_group(proc: subprocess.Popen, sig: int = signal.SIGKILL) -> None:
    """Signal the process group of `proc`, including any child command it started."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)


class AntigravitySession(Session):
    """One headless `agy` conversation, kept warm across turns on stream-json."""

    def __init__(
        self,
        agent: Antigravity,
        exe: str,
        model: str,
        effort: str | None,
        system_prompt: str,
        cwd: Path,
        env: dict[str, str],
    ) -> None:
        """Prepare a headless `agy` session in `cwd`; started on first `send`."""
        self.agent = agent
        self.exe = exe
        self.model = strip_prefix(model)
        self._price_model = agent.model_id(self.model) or self.model
        self.effort = effective_effort(self.model, effort)
        self.system_prompt = system_prompt
        self.cwd = cwd
        self.env = env
        self.conversation_id: str | None = None
        self.proc: subprocess.Popen | None = None
        self.queue: Queue = Queue()
        self.pending: list[Event] = []
        self.stderr: StderrDrain | None = None
        self.reader_error: str | None = None
        self.interrupted_at: float | None = None
        self.turn_active = False
        self.turns = 0
        self.closed = False

        # Per-turn streaming state: buffers partial `ACTIVE` text_delta chunks so
        # each `agent_response` step emits one complete text block at `DONE`.
        self._text_buffers: dict[int, list[str]] = {}
        self._step_usage: dict[str, tuple[float, int]] = {}
        self._active_tools: set[str] = set()
        self._current_response_id: str | None = None
        self._emitted_text_in_turn = False

        # Cumulative accounting across process restarts (if resumed after SIGINT).
        self._prior_cost = 0.0
        self._prior_usage: dict[str, int] = {}
        self._proc_cost = 0.0
        self._proc_usage: dict[str, int] = {}
        self._proc_step_cost = 0.0
        self._proc_step_usage: dict[str, int] = {}

    def _argv(self) -> list[str]:
        argv = [
            self.exe,
            "--no-server",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--settings",
            json.dumps(session_settings(allow_tools=True)),
            "--model",
            self.model,
        ]
        if self.effort:
            argv += ["--effort", self.effort]
        if self.conversation_id:
            argv += ["--conversation", self.conversation_id]
        return argv

    def _ensure_process(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.proc is not None:
            self._reap(_EXIT_GRACE_S)
            self._prior_cost += self._proc_cost
            for k, v in self._proc_usage.items():
                self._prior_usage[k] = self._prior_usage.get(k, 0) + v
            self._proc_cost = 0.0
            self._proc_usage = {}
            self._proc_step_cost = 0.0
            self._proc_step_usage = {}
        self.queue = Queue()
        self.reader_error = None
        self.proc = subprocess.Popen(
            self._argv(),
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert self.proc.stdout is not None and self.proc.stderr is not None
        JsonlReader(self.proc.stdout, self.queue, "antigravity").start()
        self.stderr = StderrDrain(self.proc.stderr)
        self.stderr.start()

    def _reap(self, timeout: float) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.wait()
        _kill_group(proc, signal.SIGTERM)
        if self.stderr is not None:
            self.stderr.join(timeout=2)

    def send(self, text: str) -> None:
        """Send a user turn to `agy` over `stream-json` stdin."""
        self._ensure_process()
        if self.turns == 0 and self.system_prompt.strip():
            payload = (
                f"[System Instructions]\n{self.system_prompt}\n\n[User Task]\n{text}"
            )
        else:
            payload = text
        self.turns += 1
        self.interrupted_at = None
        self.turn_active = True
        self._text_buffers.clear()
        self._step_usage.clear()
        self._active_tools.clear()
        self._current_response_id = None
        self._emitted_text_in_turn = False
        message = {"event": "user", "message": {"content": payload}}
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass  # EOF on stdout reports the process failure

    def interrupt(self) -> None:
        """Send SIGINT to end the active turn."""
        if self.proc is not None and self.proc.poll() is None:
            if self.interrupted_at is None:
                self.interrupted_at = time.monotonic()
            self.proc.send_signal(signal.SIGINT)

    def next(self, timeout: float) -> Event | None:
        """Return the next Autofit loop event, or None after `timeout` / EOF."""
        if self.pending:
            return self.pending.pop(0)
        deadline = time.monotonic() + timeout
        while True:
            proc = self.proc
            if (
                self.interrupted_at is not None
                and proc is not None
                and proc.poll() is None
                and time.monotonic() - self.interrupted_at > _INTERRUPT_GRACE_S
            ):
                _kill_group(proc)
            remaining = max(deadline - time.monotonic(), 0.0)
            try:
                event = self.queue.get(timeout=remaining)
            except Empty:
                return None
            if event is None:
                self._reap(_EXIT_GRACE_S)
                if not self.turn_active:
                    return None
                self.turn_active = False
                if self.interrupted_at is not None:
                    return self._turn_end("interrupted", limit=False)
                stderr = self.stderr.text() if self.stderr else ""
                code = proc.returncode if proc is not None else None
                if code not in (0, None) and self.closed is False:
                    self.exit_problem = f"agy exited with code {code}."
                err = self.reader_error or last_line(
                    stderr, f"agy exited with code {code}"
                )
                return self._turn_end(
                    err,
                    limit=bool(LIMIT_TEXT.search(err) or _AGY_LIMIT_TEXT.search(err)),
                )
            found = self._event(event)
            if found is not None:
                return found

    def _total_usage(self) -> tuple[float, dict[str, int]]:
        merged = dict(self._prior_usage)
        for k, v in self._proc_usage.items():
            merged[k] = merged.get(k, 0) + v
        return self._prior_cost + self._proc_cost, merged

    def _turn_end(self, error: str | None, *, limit: bool) -> TurnEnd:
        total_cost, merged_usage = self._total_usage()
        stats: dict = {"turns": self.turns, "usage": merged_usage}
        if self.conversation_id:
            stats["conversation_id"] = self.conversation_id
        return TurnEnd(
            error=error,
            limit=limit,
            cost=total_cost,
            tokens=sum(merged_usage.values()),
            stats=stats,
        )

    def _event(self, event: dict) -> Event | None:
        if event.get("type") == "_reader_error":
            self.reader_error = str(event.get("error"))
            return None
        kind = event.get("event")
        if kind == "init":
            self.conversation_id = (
                str(event.get("conversation_id") or "") or self.conversation_id
            )
            return None
        if kind == "step_update":
            return self._step_event(event.get("step_update") or {})
        if kind == "result":
            return self._result_event(event.get("result") or {})
        return None

    def _step_event(self, su: dict) -> Event | None:
        if su.get("conversation_id"):
            self.conversation_id = str(su["conversation_id"])
        step_type = su.get("step_type")
        state = su.get("state")
        raw_idx = su.get("step_index")
        step_idx = int(raw_idx) if isinstance(raw_idx, int) else 0

        if step_type == "agent_response":
            delta = su.get("text_delta")
            if isinstance(delta, str) and delta:
                self._text_buffers.setdefault(step_idx, []).append(delta)
            if state != "DONE":
                return None
            resp_id = f"turn{self.turns}-step{step_idx}"
            self._current_response_id = resp_id
            usage = su.get("usage") or {}
            buckets = usage_cost(usage)
            cost = self.agent.cost(self._price_model, buckets)
            tokens = usage_tokens(usage)
            self._step_usage[resp_id] = (cost, tokens)
            if any(buckets.values()):
                for k, v in buckets.items():
                    self._proc_step_usage[k] = self._proc_step_usage.get(k, 0) + v
                self._proc_step_cost += cost
                self._proc_usage = dict(self._proc_step_usage)
                self._proc_cost = self._proc_step_cost
            full_text = "".join(self._text_buffers.pop(step_idx, []))
            if not full_text:
                return None
            self._emitted_text_in_turn = True
            return Said(
                id=resp_id,
                blocks=[{"type": "text", "text": full_text}],
                cost=cost,
                tokens=tokens,
            )

        if step_type == "tool":
            tool_id = f"turn{self.turns}-tool{step_idx}"
            resp_id = self._current_response_id or tool_id
            cost, tokens = self._step_usage.get(resp_id, (0.0, 0))
            info = su.get("tool_info") or {}
            raw_name = str(info.get("name") or su.get("tool_name") or "tool")
            tool_name, tool_input = normalize_tool(raw_name, info.get("parameters"))
            use_block = {
                "type": "tool_use",
                "tool": tool_name,
                "input": tool_input,
                "_id": tool_id,
            }
            if state == "ACTIVE":
                self._active_tools.add(tool_id)
                return Said(
                    id=resp_id,
                    blocks=[use_block],
                    cost=cost,
                    tokens=tokens,
                )
            if state == "DONE":
                output = str(info.get("output") or "")
                err_obj = info.get("error")
                if isinstance(err_obj, dict) and err_obj.get("message") and not output:
                    output = str(err_obj["message"])
                elif isinstance(err_obj, str) and err_obj and not output:
                    output = err_obj
                is_err = bool(err_obj) or is_nonzero_command_exit(raw_name, output)
                res_event = Results(
                    [
                        {
                            "type": "tool_result",
                            "tool": tool_id,
                            "is_error": is_err,
                            "content": output,
                        }
                    ]
                )
                if tool_id not in self._active_tools:
                    self.pending.append(res_event)
                    return Said(
                        id=resp_id,
                        blocks=[use_block],
                        cost=cost,
                        tokens=tokens,
                    )
                return res_event
        return None

    def _result_event(self, res: dict) -> Event:
        if res.get("conversation_id"):
            self.conversation_id = str(res["conversation_id"])
        self.turn_active = False
        usage = res.get("usage")
        if isinstance(usage, dict) and any(usage.values()):
            buckets = usage_cost(usage)
            self._proc_usage = buckets
            self._proc_cost = self.agent.cost(self._price_model, buckets)
            self._proc_step_usage = dict(buckets)
            self._proc_step_cost = self._proc_cost
        status = str(res.get("status") or "")
        error = None
        if status != "SUCCESS":
            error = str(res.get("error") or status or "antigravity turn failed")
        end_event = self._turn_end(error, limit=error is not None and usage_limit(res))
        response_text = str(res.get("response") or "")
        if error is None and response_text and not self._emitted_text_in_turn:
            self.pending.append(end_event)
            return Said(
                id=f"turn{self.turns}-final",
                blocks=[{"type": "text", "text": response_text}],
            )
        return end_event

    def exited(self) -> bool:
        """Whether the session was closed, or died before recording a conversation."""
        if self.closed:
            return True
        if self.proc is None:
            return False
        if self.proc.poll() is None:
            return False
        # If interrupted after `init`, `conversation_id` lets a later turn resume.
        return self.conversation_id is None and not self.turn_active

    def close(self) -> str:
        """Close stdin and terminate the `agy` process group cleanly."""
        self.closed = True
        proc = self.proc
        if proc is None:
            return ""
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        killed = False
        if proc.poll() is None:
            try:
                proc.wait(timeout=_EXIT_GRACE_S)
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                proc.wait()
                killed = True
        _kill_group(proc, signal.SIGTERM)
        if self.stderr is not None:
            self.stderr.join(timeout=2)
        text = self.stderr.text() if self.stderr is not None else ""
        if self.reader_error:
            text = f"{self.reader_error}\n{text}".strip()
        if (
            proc.returncode not in (0, None)
            and not killed
            and self.interrupted_at is None
        ):
            self.exit_problem = f"agy exited with code {proc.returncode}."
        return text


class Antigravity(Agent):
    """Google Antigravity CLI (`agy`), headless on Gemini 4 models."""

    name = "antigravity"
    program = "Antigravity CLI"
    vendor = "Gemini"
    plan = "Google AI"
    models = (
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-pro-orchestrator-neon",
        "gemini-pro-orchestrator",
    )
    prices = {
        "gemini-4-neon": {
            "input": 2.5,
            "output": 15.0,
            "cache_read": 0.25,
            "cache_write": 0.0,
        },
        "gemini-4-carbon": {
            "input": 2.0,
            "output": 12.0,
            "cache_read": 0.20,
            "cache_write": 0.0,
        },
        "gemini-helium": {
            "input": 0.5,
            "output": 3.0,
            "cache_read": 0.05,
            "cache_write": 0.0,
        },
        "gemini-4-hydrogen": {
            "input": 0.3,
            "output": 2.5,
            "cache_read": 0.03,
            "cache_write": 0.0,
        },
        "gemini-pro-orchestrator-neon": {
            "input": 2.0,
            "output": 12.0,
            "cache_read": 0.20,
            "cache_write": 0.0,
        },
        "gemini-pro-orchestrator": {
            "input": 1.6,
            "output": 10.0,
            "cache_read": 0.16,
            "cache_write": 0.0,
        },
    }
    usd_per_experiment = {
        "gemini-4-neon": (0.02, 0.07),
        "gemini-4-carbon": (0.01, 0.05),
        "gemini-helium": (0.005, 0.02),
        "gemini-4-hydrogen": (0.003, 0.015),
        "gemini-pro-orchestrator-neon": (0.015, 0.06),
        "gemini-pro-orchestrator": (0.01, 0.05),
    }
    mid_turn_steers = False
    live_cost = True
    rules = (
        f"IMPORTANT: An experiment (`python {RUNNER_NAME} ...`) can run for up to "
        f"{BASH_TIMEOUT_SECONDS // 60} minutes: in `run_command`, pass "
        f"`WaitMsBeforeAsync=10000` and wait for any backgrounded task completion "
        f"before running another command. Every other command should finish within "
        f"{COMMAND_TIMEOUT_SECONDS // 60} minutes. Commands get no input on stdin.\n"
        f"IMPORTANT: Never inspect `autofit` internal source code (`inspect.getsource` "
        f"on `autofit.*`); `program.md`, `guidance/tabpfn.md` and `train.py` define "
        f"the complete contract. After at most 1-2 quick schema checks, immediately "
        f"write and run your first experiment.\n"
        f"IMPORTANT: Write files only inside your working directory.\n"
    )

    def owns(self, model: str) -> bool:
        """Any `gemini-` model, with `google/` or `antigravity/` prefix or not."""
        return strip_prefix(model).lower().startswith("gemini-")

    def model_id(self, name: str) -> str | None:
        """Resolve a model id, short alias (`agy`, `neon`, `carbon`), or tiered slug."""
        clean = normalized(strip_prefix(name))
        if clean in _ALIASES:
            return _ALIASES[clean]
        for full in self.models:
            if clean == normalized(full):
                return full
        for suffix in _EFFORT_SUFFIXES:
            if clean.endswith(suffix):
                stem = clean[: -len(suffix)]
                if stem in _ALIASES:
                    return _ALIASES[stem]
                for full in self.models:
                    if stem == normalized(full):
                        return full
        return None

    def executable(self) -> str:
        """`agy` on PATH."""
        return resolve_executable()

    def ready(self, model: str) -> None:
        """`agy` on PATH and recent enough for headless `stream-json`."""
        from autofit.prerequisites import program_version

        exe = resolve_executable()
        version = program_version(exe)
        if version is not None and version < MIN_AGY:
            found = ".".join(map(str, version))
            raise RuntimeError(f"Antigravity CLI {found} is too old. {UPDATE_AGY}")

    def account(self) -> str | None:
        """Who pays, from `GEMINI_API_KEY` or `agy login --status`."""
        try:
            exe = resolve_executable()
        except RuntimeError:
            return None
        if str(os.environ.get("GEMINI_API_KEY") or "").strip():
            return "api_key"
        signed_in, status = login_status(exe)
        return account_of(status) if signed_in else None

    def checks(self) -> tuple[list[Check], str | None]:
        """Antigravity CLI found, recent enough, and signed in."""
        from autofit.prerequisites import program_version

        try:
            exe = resolve_executable()
        except RuntimeError as e:
            return (
                [Check("antigravity", False, "Antigravity CLI not found", str(e))],
                None,
            )
        rows = [Check("antigravity", True, f"Antigravity CLI at {exe}")]
        version = program_version(exe)
        rows.append(
            Check(
                "antigravity_version",
                version is None or version >= MIN_AGY,
                f"Antigravity CLI {'.'.join(map(str, version))}"
                if version
                else "Antigravity CLI version unknown",
                UPDATE_AGY,
            )
        )
        signed_in, status = login_status(exe)
        has_api_key = bool(str(os.environ.get("GEMINI_API_KEY") or "").strip())
        ok_auth = signed_in or has_api_key
        detail = (
            f"Antigravity: {last_line(status)}"
            if signed_in
            else (
                "Antigravity: GEMINI_API_KEY set"
                if has_api_key
                else "Antigravity CLI is not signed in"
            )
        )
        rows.append(
            Check(
                "antigravity_login",
                ok_auth,
                detail,
                "Run `agy login` once, or set GEMINI_API_KEY.",
            )
        )
        return rows, account_of(status) if ok_auth else None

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
        """Start an isolated headless `agy` session in `working_dir`."""
        return AntigravitySession(
            self,
            resolve_executable(),
            model,
            effort,
            system_prompt,
            working_dir,
            {**env, "AGY_CLI_GRAPHICS": "off", "AGY_CLI_OSC94": "off"},
        )

    def ask(
        self, system: str, prompt: str, model: str, timeout: float, env: dict[str, str]
    ) -> tuple[str, float]:
        """One answer from `agy -p` without tools or session secrets."""
        clean_model = strip_prefix(model)
        plain = {
            k: v
            for k in (
                "PATH",
                "HOME",
                "LANG",
                "GEMINI_API_KEY",
                "GOOGLE_APPLICATION_CREDENTIALS",
            )
            if (v := env.get(k) or os.environ.get(k))
        }
        plain["AGY_CLI_GRAPHICS"] = "off"
        plain["AGY_CLI_OSC94"] = "off"
        combined = f"[System Instructions]\n{system}\n\n{prompt}" if system else prompt
        with tempfile.TemporaryDirectory(prefix="autofit-agy-ask-") as folder:
            argv = [
                resolve_executable(),
                "--no-server",
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--settings",
                json.dumps(session_settings(allow_tools=False)),
                "--model",
                clean_model,
                "-p",
                combined,
            ]
            done = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=plain,
                check=False,
                cwd=folder,
            )
        try:
            out = json.loads(done.stdout)
        except json.JSONDecodeError:
            out = None
        if (
            done.returncode != 0
            or not isinstance(out, dict)
            or out.get("status") != "SUCCESS"
        ):
            err = str(out.get("error") or "") if isinstance(out, dict) else ""
            raise RuntimeError(
                f"agy exited {done.returncode}: "
                + (err or last_line(done.stderr or done.stdout or ""))
            )
        price_model = self.model_id(clean_model) or clean_model
        cost = self.cost(price_model, usage_cost(out.get("usage") or {}))
        return str(out.get("response") or ""), cost
