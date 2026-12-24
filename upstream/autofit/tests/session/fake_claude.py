"""A fake `claude` (Claude Code headless) for the tests: no LLM, deterministic, fast.

`session_helpers.fake_env` puts a `claude` wrapper on PATH that runs this file.

`claude auth status` answers logged in, or $FAKE_CLAUDE_AUTH. It speaks the
stream-json the agent loop uses: each user message on stdin starts a turn that
"runs an experiment" by
copying the baseline under the name fake_exp_<n>, with a worse score each time,
then ends with a `result` carrying the cost so far. After each experiment it runs
the PostToolUse hook from `--settings`, as Claude Code does, so steers in the
loop's inbox reach it.

With $FAKE_CLAUDE_HANG it runs one experiment; a later turn then stays busy, running
the hook every 0.2 s (an agent in the middle of its tool calls), until it is
interrupted. With $FAKE_CLAUDE_LIMIT=<n>, the first turn after n experiments fails
on the Claude account's usage limit, as Claude Code reports it; with
$FAKE_CLAUDE_LIMIT_EXIT it then quits. While Autofit holds the session at a limit
(`limit` in the controls), a turn runs no experiment, as `run.py`'s gate would hold
it. The model and effort it starts with, every line it receives, and every message
the hook hands it, are appended to $FAKE_CLAUDE_LOG.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from queue import Empty, Queue

if sys.argv[1:2] == ["--version"]:
    print(os.environ.get("FAKE_CLAUDE_VERSION", "2.1.354 (Claude Code)"))
    sys.exit(0)

if sys.argv[1:3] == ["auth", "status"]:
    print(
        os.environ.get("FAKE_CLAUDE_AUTH")
        or json.dumps({"loggedIn": True, "authMethod": "fake"})
    )
    sys.exit(0)

log = open(os.environ["FAKE_CLAUDE_LOG"], "a")
hang = bool(os.environ.get("FAKE_CLAUDE_HANG"))
limit = int(os.environ.get("FAKE_CLAUDE_LIMIT") or 0)
limit_exit = bool(os.environ.get("FAKE_CLAUDE_LIMIT_EXIT"))
limited = False  # refused once already
settings = json.loads(sys.argv[sys.argv.index("--settings") + 1])
hook_command = settings["hooks"]["PostToolUse"][0]["hooks"][0]["command"]
log.write(
    json.dumps(
        {
            "type": "started",
            "model": sys.argv[sys.argv.index("--model") + 1],
            "effort": sys.argv[sys.argv.index("--effort") + 1],
        }
    )
    + "\n"
)
log.flush()
n = 0
responses = 0


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def note(entry: dict) -> None:
    log.write(json.dumps(entry) + "\n")
    log.flush()


def run_hook() -> None:
    """The PostToolUse hook, as Claude Code runs it; what it hands over is logged."""
    out = subprocess.run(shlex.split(hook_command), capture_output=True, text=True)
    if out.stdout.strip():
        context = json.loads(out.stdout)["hookSpecificOutput"]["additionalContext"]
        note({"type": "hook_context", "text": context})


def assistant(*blocks: dict) -> None:
    global responses
    responses += 1
    message = {
        "id": f"msg_{responses}",
        "content": list(blocks),
        "usage": {"output_tokens": 10},
    }
    emit({"type": "assistant", "message": message})


def run_experiment() -> None:
    global n
    n += 1
    session = max(Path.cwd().glob("experiments*"), key=lambda d: d.stat().st_mtime)
    lines = (session / "experiments.jsonl").read_text().splitlines()
    recs = [json.loads(line) for line in lines if line.strip()]
    base = recs[0]
    taken = {r["name"] for r in recs}
    name = next(
        f"fake_exp_{i}" for i in range(n, 10_000) if f"fake_exp_{i}" not in taken
    )
    d = session / f"{len(recs) + 1:03d}_{name}"
    shutil.copytree(base["dir"], d)
    m = dict(base["metrics"])
    m["score"] = m["score"] - 0.01 * n if m["score"] > 0.5 else m["score"] + 0.01 * n
    rec = {**base, "name": name, "dir": str(d), "metrics": m, "description": "fake"}
    rec.pop("ensemble", None)
    with open(session / "experiments.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def held_at_a_limit() -> bool:
    try:
        control = json.loads((Path.cwd() / "_control.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(control.get("limit"))


def turn() -> None:
    if held_at_a_limit():
        assistant({"type": "text", "text": "Waiting."})
        emit({"type": "result", "subtype": "success", "is_error": False})
        return
    assistant({"type": "text", "text": "Trying."})
    assistant(
        {
            "type": "tool_use",
            "id": f"t{n + 1}",
            "name": "Bash",
            "input": {"command": "python run.py"},
        }
    )
    run_experiment()
    run_hook()
    emit(
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": f"t{n}", "content": "ok"}
                ]
            },
        }
    )
    assistant({"type": "text", "text": "done"})
    emit(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "total_cost_usd": 0.01 * n,
            "usage": {"output_tokens": 20},
        }
    )


inbox: Queue = Queue()


def read_stdin() -> None:
    for line in sys.stdin:
        note(json.loads(line))
        inbox.put(json.loads(line))
    inbox.put(None)


threading.Thread(target=read_stdin, daemon=True).start()
busy = False  # a hanging turn: the agent keeps calling tools until interrupted
while True:
    try:
        msg = inbox.get(timeout=0.2)
    except Empty:
        if busy:
            run_hook()
        continue
    if msg is None:
        break
    if msg.get("type") == "control_request":
        emit({"type": "control_response", "response": {"subtype": "success"}})
        emit(
            {
                "type": "result",
                "subtype": "error_during_execution",
                "is_error": True,
                "total_cost_usd": 0.01 * n,
            }
        )
        busy = False
    elif msg.get("type") == "user":
        if hang and n >= 1:
            busy = True
        elif limit and n >= limit and not limited:
            limited = True
            emit(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": True,
                    "api_error": "usage_limit_reached",
                    "result": "You've hit your limit · resets 3pm (UTC)",
                    "total_cost_usd": 0.01 * n,
                }
            )
            if limit_exit:
                break
        else:
            turn()
