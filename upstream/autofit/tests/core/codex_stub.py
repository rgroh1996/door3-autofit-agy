"""A scripted stand-in for `codex exec --json`, for the Codex agent's unit tests.

`run(...)` writes it as the `codex` executable and runs the agent loop against it
with a Codex model. Its n-th call (`codex exec`, then `codex exec resume`) reads
its prompt from stdin and prints the n-th list of events in `turns`, as JSON
lines. Two pseudo-events act instead of printing: `{"type": "_take"}` hands over
what waits in the loop's inbox, as `run.py` does after an experiment, and
`{"type": "_hang"}` waits until it is interrupted (SIGINT), then exits as Codex
does, without a `turn.completed`; `{"type": "_hang_hard"}` ignores SIGINT and
waits to be killed. Each call's argv, environment, prompt and the sign-in its
Codex folder links to go to a log the test reads. The user's own Codex folder
is `tmp_path / "user-codex"` (`CODEX_HOME`), with an `auth.json`.
"""

from __future__ import annotations

import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from autofit import hooks
from autofit.agents import codex
from autofit.core import agent

from .claude_stub import Run, work_dir

_SCRIPT = """#!{python}
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, {src!r})
from autofit import steer_hook

turns = json.loads(os.environ["STUB_TURNS"])
log = Path(os.environ["STUB_LOG"])
calls = [json.loads(line) for line in log.read_text().splitlines()]
n = len(calls)
prompt = sys.stdin.read()
auth = Path(os.environ.get("CODEX_HOME", "")) / "auth.json"
with log.open("a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ),
                        "prompt": prompt,
                        "auth": os.path.realpath(auth) if auth.exists() else None,
                        "auth_link": auth.is_symlink()}}) + "\\n")
if n == 0:
    print(json.dumps({{"type": "thread.started", "thread_id": "thread-1"}}), flush=True)
print(json.dumps({{"type": "turn.started"}}), flush=True)
for event in (turns[n] if n < len(turns) else []):
    if event["type"] == "_take":
        inbox = os.environ.get("AUTOFIT_STEER_INBOX")
        code = os.environ.get("AUTOFIT_STEER_CODE")
        taken = [steer_hook.message(t, code, user=u) for t, u in steer_hook.take(inbox)]
        with open(os.environ["STUB_TAKEN"], "a") as f:
            f.write(json.dumps(taken) + "\\n")
    elif event["type"] == "_hang_hard":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        while True:
            time.sleep(0.05)
    elif event["type"] == "_hang":
        stop = []
        signal.signal(signal.SIGINT, lambda *a: stop.append(1))
        while not stop:
            time.sleep(0.05)
        sys.exit(1)
    else:
        print(json.dumps(event), flush=True)
"""


def said(text: str, item: str = "m1") -> dict:
    """The agent's message."""
    return {
        "type": "item.completed",
        "item": {"id": item, "type": "agent_message", "text": text},
    }


def command(cmd: str = "python run.py x/train.py", item: str = "c1") -> list[dict]:
    """A shell command, started and finished."""
    return [
        {
            "type": "item.started",
            "item": {"id": item, "type": "command_execution", "command": cmd},
        },
        {
            "type": "item.completed",
            "item": {
                "id": item,
                "type": "command_execution",
                "command": cmd,
                "aggregated_output": "score 0.87\n",
                "exit_code": 0,
            },
        },
    ]


def completed(input_tokens: int = 1000, cached: int = 0, output: int = 100) -> dict:
    """The end of a turn, with its usage."""
    return {
        "type": "turn.completed",
        "usage": {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached,
            "output_tokens": output,
        },
    }


def failed(message: str) -> dict:
    """A failed turn."""
    return {"type": "turn.failed", "error": {"message": message}}


TAKE = {"type": "_take"}
HANG = {"type": "_hang"}
HANG_HARD = {"type": "_hang_hard"}


def file_change(path: str = "x/train.py", item: str = "f1") -> dict:
    """Codex edited a file: its use and its result in one event."""
    return {
        "type": "item.completed",
        "item": {
            "id": item,
            "type": "file_change",
            "changes": [{"path": path, "kind": "add"}],
            "status": "completed",
        },
    }


class CodexRun(Run):
    """What one loop run against the stub left: its calls and what `_take` took."""

    @property
    def calls(self) -> list[dict]:
        log = self.work.parent / "stub_log.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()]

    @property
    def taken(self) -> list[list[str]]:
        path = self.work.parent / "stub_taken.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]


def run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[dict]],
    *,
    max_iterations: int = 2,
    model: str = "codex",
    on_event: Callable[[dict], None] | None = None,
    **options: object,
) -> CodexRun:
    """Run the agent loop on Codex against the stub; errors from the loop propagate."""
    src = str(Path(codex.__file__).resolve().parents[2])
    script = tmp_path / "codex_stub"
    script.write_text(_SCRIPT.format(python=sys.executable, src=src))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    work = work_dir(tmp_path)
    monkeypatch.setattr(codex, "resolve_executable", lambda: str(script))
    monkeypatch.setenv("STUB_TURNS", json.dumps(turns))
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "stub_log.jsonl"))
    monkeypatch.setenv("STUB_TAKEN", str(tmp_path / "stub_taken.jsonl"))
    (tmp_path / "stub_log.jsonl").touch()
    user_codex = tmp_path / "user-codex"
    user_codex.mkdir(exist_ok=True)
    (user_codex / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    (user_codex / "AGENTS.md").write_text("The user's own instructions.")
    monkeypatch.setenv("CODEX_HOME", str(user_codex))
    events: list[dict] = []

    def listen(event: dict) -> None:
        events.append(event)
        if on_event is not None:
            on_event(event)

    hooks.set_listener(listen)
    try:
        out = agent.run_agent_loop(
            str(work), max_iterations=max_iterations, model=model, **options
        )
    finally:
        hooks.set_listener(None)
    return CodexRun(out, events, work, {})
