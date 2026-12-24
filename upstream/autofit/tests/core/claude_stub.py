"""A scripted stand-in for Claude Code headless, for the agent loop's unit tests.

`run(...)` writes it as the `claude` executable and runs the loop against it. For
the n-th user message on stdin it prints the n-th list of events in `turns`, in
Claude Code's stream-json; an interrupt ends the turn as Claude Code does. Two
pseudo-events act instead of printing: `{"type": "_hook"}` runs the PostToolUse
hook from `--settings` (as Claude Code does after a tool call) and
`{"type": "_budget", "max_iterations": n}` raises the session's budget. Every
line it receives and every message the hook hands it go to a log the test reads.
"""

from __future__ import annotations

import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from autofit import hooks
from autofit.agents import claude
from autofit.core import agent

_SCRIPT = """#!{python}
import json, os, shlex, subprocess, sys
from pathlib import Path
turns = json.loads(os.environ["STUB_TURNS"])
log = open(os.environ["STUB_LOG"], "a")
with open(os.environ["STUB_SEEN"], "w") as f:
    json.dump({{"argv": sys.argv[1:], "env": dict(os.environ)}}, f)
settings = json.loads(sys.argv[sys.argv.index("--settings") + 1])
hook = settings["hooks"]["PostToolUse"][0]["hooks"][0]["command"]
if os.environ.get("STUB_EXIT_EARLY"):
    sys.exit(0)
n = 0
for line in sys.stdin:
    msg = json.loads(line)
    log.write(json.dumps(msg) + "\\n")
    log.flush()
    if msg.get("type") == "control_request":
        ok = {{"type": "control_response", "response": {{"subtype": "success"}}}}
        print(json.dumps(ok), flush=True)
        end = {{"type": "result", "subtype": "error_during_execution",
               "is_error": True, "total_cost_usd": 0.01}}
        print(json.dumps(end), flush=True)
        continue
    if msg.get("type") != "user" or n >= len(turns):
        continue
    for event in turns[n]:
        if event["type"] == "_hook":
            out = subprocess.run(shlex.split(hook), capture_output=True, text=True)
            if out.stdout.strip():
                ctx = json.loads(out.stdout)["hookSpecificOutput"]["additionalContext"]
                log.write(json.dumps({{"type": "hook_context", "text": ctx}}) + "\\n")
                log.flush()
        elif event["type"] == "_budget":
            session = max(Path.cwd().glob("experiments*"))
            budget = json.loads((session / "_budget.json").read_text())
            budget["max_iterations"] = event["max_iterations"]
            (session / "_budget.json").write_text(json.dumps(budget))
        else:
            print(json.dumps(event), flush=True)
    n += 1
"""


def assistant(*blocks: dict, msg_id: str | None = None) -> dict:
    message = {"content": list(blocks), "usage": {"output_tokens": 10}}
    if msg_id:
        message["id"] = msg_id
    return {"type": "assistant", "message": message}


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def update(value: str) -> dict:
    """A progress update; the model's own reasoning is one with no text."""
    return {"type": "thinking", "thinking": value, "signature": "SIG"}


def bash(command: str = "python run.py") -> dict:
    return {
        "type": "tool_use",
        "id": "t1",
        "name": "Bash",
        "input": {"command": command},
    }


def tool_result(value: str = "ok") -> dict:
    return {
        "type": "user",
        "message": {
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": value}]
        },
    }


def result(cost: float = 0.5, **extra: object) -> dict:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "total_cost_usd": cost,
        **extra,
    }


HOOK = {"type": "_hook"}


def write_session(work: Path, *, records: int, max_iterations: int) -> None:
    """A session dir whose budget the loop reads to decide on continue prompts."""
    session = work / "experiments_abc"
    session.mkdir()
    budget = {"max_iterations": max_iterations, "metric": "rmse", "use_ensemble": False}
    (session / "_budget.json").write_text(json.dumps(budget))
    rec = {"status": "success", "metrics": {"score": 1.0}}
    (session / "experiments.jsonl").write_text(
        "".join(json.dumps(rec) + "\n" for _ in range(records))
    )


class Run:
    """What one loop run against the stub left: its return, events and logs."""

    def __init__(self, text: str, events: list[dict], work: Path, seen: dict) -> None:
        self.text = text
        self.events = events
        self.work = work
        self.seen = seen

    @property
    def received(self) -> list[dict]:
        log = self.work.parent / "stub_log.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()]

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


def work_dir(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    (work / "program.md").write_text("program")
    return work


def run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[dict]],
    *,
    max_iterations: int = 2,
    exit_early: bool = False,
    context: str | None = None,
    on_event: Callable[[dict], None] | None = None,
    **options: object,
) -> Run:
    """Run the agent loop against the stub; errors from the loop propagate.

    `on_event` sees each hook event as the host would, in the loop's thread.
    """
    script = tmp_path / "claude_stub"
    script.write_text(_SCRIPT.format(python=sys.executable))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    work = work_dir(tmp_path)
    seen = tmp_path / "stub_seen.json"
    monkeypatch.setattr(claude, "resolve_executable", lambda: str(script))
    monkeypatch.setenv("STUB_TURNS", json.dumps(turns))
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "stub_log.jsonl"))
    monkeypatch.setenv("STUB_SEEN", str(seen))
    if exit_early:
        monkeypatch.setenv("STUB_EXIT_EARLY", "1")
    (tmp_path / "stub_log.jsonl").touch()
    events: list[dict] = []

    def listen(event: dict) -> None:
        events.append(event)
        if on_event is not None:
            on_event(event)

    hooks.set_listener(listen)
    try:
        out = agent.run_agent_loop(
            str(work), max_iterations=max_iterations, context=context, **options
        )
    finally:
        hooks.set_listener(None)
    return Run(out, events, work, json.loads(seen.read_text()) if seen.exists() else {})
