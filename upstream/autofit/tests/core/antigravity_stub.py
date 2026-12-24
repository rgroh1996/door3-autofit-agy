"""A scripted stand-in for `agy --input-format stream-json`, for unit tests.

`run(...)` writes a Python script as the `agy` executable and runs Autofit's
agent loop against it on an Antigravity Gemini model. Unlike `codex exec` (one
process per turn), `agy` keeps a single streaming process open across turns on
stdin (`{"event": "user", "message": {"content": ...}}`), unless interrupted by
SIGINT, after which a resumed turn launches a new process with
`--conversation <id>`. Both single-process multi-turn and resumed multi-process
flows are recorded in `stub_log.jsonl`.
"""

from __future__ import annotations

import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from autofit import hooks
from autofit.agents import antigravity
from autofit.core import agent

from .claude_stub import Run, work_dir

_SCRIPT = """#!{python}
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, {src!r})
from autofit import steer_hook

turns = json.loads(os.environ["STUB_TURNS"])
proc_log = Path(os.environ["STUB_PROC_LOG"])
turn_log = Path(os.environ["STUB_LOG"])

if "--version" in sys.argv[1:]:
    print(os.environ.get("STUB_AGY_VERSION", "1.6.3"))
    sys.exit(0)
if sys.argv[1:3] == ["login", "--status"]:
    print("Signed in as gm@priorlabs.ai (Google OAuth).")
    sys.exit(0)

with proc_log.open("a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ)}}) + "\\n")

conv_id = "conv-agy-1"
if "--conversation" in sys.argv:
    conv_id = sys.argv[sys.argv.index("--conversation") + 1]

print(json.dumps({{
    "event": "init",
    "conversation_id": conv_id,
    "init": {{"cwd": os.getcwd(), "permission_mode": "always-proceed"}}
}}), flush=True)

cum_in = 0
cum_cache = 0
cum_out = 0
local_turns = 0

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    existing = [
        json.loads(line)
        for line in turn_log.read_text().splitlines()
        if line.strip()
    ]
    n = len(existing)
    with turn_log.open("a") as f:
        f.write(json.dumps({{
            "turn": n,
            "event": msg.get("event"),
            "prompt": (msg.get("message") or {{}}).get("content", ""),
            "argv": sys.argv[1:],
        }}) + "\\n")
    local_turns += 1
    events = turns[n] if n < len(turns) else []
    for ev in events:
        kind = ev.get("_stub")
        if kind == "take":
            inbox = os.environ.get("AUTOFIT_STEER_INBOX")
            code = os.environ.get("AUTOFIT_STEER_CODE")
            taken = [
                steer_hook.message(t, code, user=u)
                for t, u in steer_hook.take(inbox)
            ]
            with open(os.environ["STUB_TAKEN"], "a") as f:
                f.write(json.dumps(taken) + "\\n")
        elif kind == "hang_hard":
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            while True:
                time.sleep(0.05)
        elif kind == "hang":
            stop = []
            signal.signal(signal.SIGINT, lambda *a: stop.append(1))
            while not stop:
                time.sleep(0.05)
            print(json.dumps({{
                "event": "result",
                "result": {{
                    "conversation_id": conv_id,
                    "status": "ERROR",
                    "response": "",
                    "error": "interrupted",
                    "num_turns": local_turns,
                    "usage": {{
                        "input_tokens": cum_in,
                        "cache_read_tokens": cum_cache,
                        "output_tokens": cum_out,
                        "total_tokens": cum_in + cum_out,
                    }},
                }},
            }}), flush=True)
            sys.exit(1)
        elif kind == "result":
            cum_in += ev.get("in_add", 0)
            cum_cache += ev.get("cache_add", 0)
            cum_out += ev.get("out_add", 0)
            print(json.dumps({{
                "event": "result",
                "result": {{
                    "conversation_id": conv_id,
                    "status": ev.get("status", "SUCCESS"),
                    "response": ev.get("response", ""),
                    "error": ev.get("error", ""),
                    "num_turns": local_turns,
                    "usage": {{
                        "input_tokens": ev.get("input_tokens", cum_in),
                        "cache_read_tokens": ev.get("cache_read_tokens", cum_cache),
                        "output_tokens": ev.get("output_tokens", cum_out),
                        "thinking_tokens": ev.get("thinking_tokens", 0),
                        "total_tokens": (
                            ev.get("input_tokens", cum_in)
                            + ev.get("output_tokens", cum_out)
                        ),
                    }},
                }},
            }}), flush=True)
        else:
            su = ev.get("step_update") or {{}}
            u = su.get("usage") or {{}}
            if su.get("state") == "DONE":
                cum_in += int(u.get("input_tokens") or 0)
                cum_cache += int(u.get("cache_read_tokens") or 0)
                cum_out += int(u.get("output_tokens") or 0)
            print(json.dumps(ev), flush=True)
"""


def streamed_text(
    chunks: list[str],
    *,
    step_index: int = 1,
    input_tokens: int = 1000,
    cache_read_tokens: int = 0,
    output_tokens: int = 100,
) -> list[dict]:
    """An `agent_response` streamed in partial `ACTIVE` text_delta chunks."""
    if not chunks:
        return [
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-agy-1",
                    "step_index": step_index,
                    "state": "DONE",
                    "step_type": "agent_response",
                    "usage": {
                        "input_tokens": input_tokens,
                        "cache_read_tokens": cache_read_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                    },
                },
            }
        ]
    events = [
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-agy-1",
                "step_index": step_index,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "text_delta": chunk,
            },
        }
        for chunk in chunks[:-1]
    ]
    events.append(
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-agy-1",
                "step_index": step_index,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": chunks[-1],
                "usage": {
                    "input_tokens": input_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            },
        }
    )
    return events


def said(
    text: str,
    *,
    step_index: int = 1,
    input_tokens: int = 1000,
    cache_read_tokens: int = 0,
    output_tokens: int = 100,
) -> list[dict]:
    """A single-chunk `agent_response` step."""
    return streamed_text(
        [text] if text else [],
        step_index=step_index,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        output_tokens=output_tokens,
    )


def command(
    cmd: str = "python run.py x/train.py",
    *,
    step_index: int = 2,
    output: str = "score 0.8912\n",
) -> list[dict]:
    """A `run_command` tool step (`ACTIVE` then `DONE`)."""
    return [
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-agy-1",
                "step_index": step_index,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": cmd},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-agy-1",
                "step_index": step_index,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": cmd},
                    "output": output,
                },
            },
        },
    ]


def write_done_only(path: str = "x/train.py", *, step_index: int = 3) -> dict:
    """A `write_file` tool step reported straight as `DONE`."""
    return {
        "event": "step_update",
        "step_update": {
            "conversation_id": "conv-agy-1",
            "step_index": step_index,
            "state": "DONE",
            "step_type": "tool",
            "tool_name": "write_file",
            "tool_info": {
                "name": "write_file",
                "parameters": {"Path": path, "Content": "# script"},
                "output": "Created file.",
            },
        },
    }


def completed(response: str = "", **extra: object) -> dict:
    """Successful turn `result`."""
    return {"_stub": "result", "status": "SUCCESS", "response": response, **extra}


def failed(message: str) -> dict:
    """Failed turn `result`."""
    return {"_stub": "result", "status": "ERROR", "error": message}


TAKE = {"_stub": "take"}
HANG = {"_stub": "hang"}
HANG_HARD = {"_stub": "hang_hard"}


class AntigravityRun(Run):
    """Recorded results from one agent-loop execution against `agy` stub."""

    @property
    def processes(self) -> list[dict]:
        log = self.work.parent / "stub_proc.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines() if line]

    @property
    def calls(self) -> list[dict]:
        log = self.work.parent / "stub_log.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines() if line]

    @property
    def taken(self) -> list[list[str]]:
        path = self.work.parent / "stub_taken.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]


def run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[dict]],
    *,
    max_iterations: int = 2,
    model: str = "antigravity",
    on_event: Callable[[dict], None] | None = None,
    **options: object,
) -> AntigravityRun:
    """Run Autofit's agent loop on Antigravity against the scripted `agy` stub."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = str(Path(antigravity.__file__).resolve().parents[2])
    script = tmp_path / "agy_stub"
    script.write_text(_SCRIPT.format(python=sys.executable, src=src))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    work = work_dir(tmp_path)
    monkeypatch.setattr(antigravity, "resolve_executable", lambda: str(script))
    monkeypatch.setenv("STUB_TURNS", json.dumps(turns))
    monkeypatch.setenv("STUB_PROC_LOG", str(tmp_path / "stub_proc.jsonl"))
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "stub_log.jsonl"))
    monkeypatch.setenv("STUB_TAKEN", str(tmp_path / "stub_taken.jsonl"))
    (tmp_path / "stub_proc.jsonl").touch()
    (tmp_path / "stub_log.jsonl").touch()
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
    return AntigravityRun(out, events, work, {})
