"""The user's controls over a running loop, shared through files in the work dir.

A host (or anyone) writes `_control.json` in the Autofit working directory; the
loop reads it where it matters:

    {"paused": bool,        # experiments wait before they run
     "approval": bool,      # each experiment waits for approve / edit / skip
     "ensemble": {"pin": [dir names], "exclude": [dir names],
                  "single": bool},  # the final model: the best experiment alone
     "question": str,       # what the agent stopped to ask; the loop is paused
     "owner": pid}          # the host running the fit; gates give up without it

`gate` runs in `run.py` before every agent experiment: it waits while the loop is
paused and, in approval mode, asks the user through `_pending/<experiment>.json`
and waits for `_pending/<experiment>.answer.json`. An experiment it lets through
is marked in `_running/<experiment>.json` until `run.py` ends (`running`); one it
holds back (skipped, to be changed, undecided) is noted in `_held.jsonl` (`held`),
with `by` set when the host skipped it for the user (`budget`, `stop`).
Once the host writes `_stopping` (`request_stop`), the gate lets nothing run.
`ensemble_control` gives the greedy ensemble its pinned and excluded members;
`single_model` says whether the final model is the best experiment alone.

Standard library only: `run.py` loads this file by path, before any of autofit
is imported (see `worker.py`).
"""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import time
from pathlib import Path

CONTROL_FILE = "_control.json"
# The marker at the start of any line, past markdown and list marks
# (`**Question…:**`, `**Question…**:`, `1. Question…:`), its colon left out only
# where the marker ends the line (a heading: `## Question for the user`).
_ASKS = re.compile(
    r"^[\s*_#>`\d.]*question for the user[\s*_`]*(?::|$)",
    re.IGNORECASE | re.MULTILINE,
)


def asks(text: str) -> bool:
    """Whether the agent's message stops to ask the user."""
    return bool(_ASKS.search(text))


# The marker as `asks` finds it, with the markdown that closes it after the colon
# (`**Question for the user:**`), for taking it out.
_MARKER = re.compile(
    r"^[\s*_#>`\d.]*question for the user[\s*_`]*(?::[*_`]*|$)[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


def without_marker(text: str) -> str:
    """The agent's question without its first question marker, for the user."""
    return _MARKER.sub("", text, count=1).strip()


PENDING_DIR = "_pending"
RUNNING_DIR = "_running"
HELD_LOG = "_held.jsonl"
STOP_FILE = "_stopping"
# The run's steering code, set by the agent loop for `run.py` (see `_from_user`).
STEER_CODE_ENV = "AUTOFIT_STEER_CODE"
# The loop's inbox of steers, set for `run.py` when the agent takes no message
# during its turn (Codex): `run.py` prints what waits there after each experiment.
STEER_INBOX_ENV = "AUTOFIT_STEER_INBOX"
_POLL_S = 0.5


def read_control(work_dir: str | Path) -> dict:
    """The work dir's controls ({} when none are set or the file is unreadable)."""
    try:
        data = json.loads((Path(work_dir) / CONTROL_FILE).read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_control(work_dir: str | Path, **changes: object) -> dict:
    """Merge `changes` into the controls, atomically; returns the new controls.

    Unpausing also drops the agent's question and the limit that paused it:
    whatever resumed the loop, it no longer waits for an answer or a reset.
    """
    path = Path(work_dir) / CONTROL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if changes.get("paused") is False:
        changes = {"question": None, "question_paused": None, "limit": None, **changes}
    control = {**read_control(work_dir), **changes}
    write_json(path, control)
    return control


def write_json(path: Path, data: object) -> None:
    """Write JSON atomically, through a temp file of its own (writers may overlap)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def ensemble_control(experiments_dir: str | Path) -> tuple[list[str], set[str]]:
    """Pinned (in order) and excluded experiment dirs of a session's ensemble."""
    ensemble = read_control(Path(experiments_dir).parent).get("ensemble") or {}
    return list(ensemble.get("pin") or []), set(ensemble.get("exclude") or [])


def single_model(experiments_dir: str | Path) -> bool:
    """Whether the user chose the best experiment alone as the final model."""
    ensemble = read_control(Path(experiments_dir).parent).get("ensemble") or {}
    return bool(ensemble.get("single"))


def model_controls(experiments_dir: str | Path) -> dict:
    """The controls the final model is built with, in one comparable form."""
    pin, exclude = ensemble_control(experiments_dir)
    return {
        "pin": pin,
        "exclude": sorted(exclude),
        "single": single_model(experiments_dir),
    }


def describe(train_py: str | Path) -> dict:
    """What an experiment says about itself: its name, description and script."""
    path = Path(train_py)
    try:
        text = path.read_text()
    except OSError:
        text = ""
    out = {"experiment": path.parent.name, "train_py": str(path.resolve())}
    return out | evaluate_strings(text, ("experiment_name", "description"))


def evaluate_strings(source: str, names: tuple[str, ...]) -> dict:
    """The string arguments `names` of the script's `evaluate(...)` call.

    Read from the syntax tree, so a string split over several lines (implicit
    concatenation in parentheses) counts; a value that is not a plain string, or
    a script that does not parse, gives None.
    """
    found: dict = dict.fromkeys(names)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return found
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "evaluate":
            continue
        for keyword in node.keywords:
            if keyword.arg in found and isinstance(keyword.value, ast.Constant):
                value = keyword.value.value
                found[keyword.arg] = value if isinstance(value, str) else None
    return found


def pending(work_dir: str | Path) -> list[dict]:
    """Experiments waiting for the user's decision, oldest first (stale ones go).

    One the user has answered no longer waits, even before `run.py` reads the
    answer.
    """
    folder = Path(work_dir) / PENDING_DIR
    return [
        e
        for e in _live_entries(folder)
        if not (folder / f"{e['experiment']}.answer.json").exists()
    ]


def answered(work_dir: str | Path, experiment: str) -> dict | None:
    """The answer to a waiting experiment that `run.py` has not read yet, or None."""
    path = Path(work_dir) / PENDING_DIR / f"{experiment}.answer.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def request_stop(work_dir: str | Path) -> None:
    """Tell every gate that the user stopped the session: nothing runs any more."""
    path = Path(work_dir) / STOP_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def clear_stop(work_dir: str | Path) -> None:
    """Let experiments run again (a new fit or round starts)."""
    (Path(work_dir) / STOP_FILE).unlink(missing_ok=True)


def stop_requested(work_dir: str | Path) -> bool:
    """Whether the user stopped the session."""
    return (Path(work_dir) / STOP_FILE).exists()


def mark_running(train_py: str | Path) -> Path:
    """Mark an experiment the gate let through as running; returns the marker.

    `run.py` removes the marker when the experiment ends.
    """
    path = Path(train_py).resolve()
    folder = path.parents[2] / RUNNING_DIR
    folder.mkdir(exist_ok=True)
    entry = {**describe(path), "ts": time.time(), "pid": os.getpid()}
    marker = folder / f"{entry['experiment']}.json"
    write_json(marker, entry)
    return marker


def running(work_dir: str | Path) -> list[dict]:
    """Experiments running now, oldest first (stale markers are removed)."""
    return _live_entries(Path(work_dir) / RUNNING_DIR)


def _live_entries(folder: Path) -> list[dict]:
    """The entries in `folder` whose `run.py` is alive, oldest first.

    An entry whose `run.py` is gone (killed by a stop, a timeout or a crash before
    it could clean up) is removed, with its answer if it has one.
    """
    entries = []
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith(".answer.json"):
            continue
        try:
            entry = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(entry, dict) or entry.get("experiment") != path.stem:
            continue
        if not pid_alive(entry.get("pid")):
            path.unlink(missing_ok=True)
            path.with_name(f"{path.stem}.answer.json").unlink(missing_ok=True)
            continue
        entries.append(entry)
    return sorted(entries, key=lambda e: e.get("ts", 0))


def clear_pending(work_dir: str | Path) -> None:
    """Drop every request, answer and kept approval (a new fit or round has none)."""
    folder = Path(work_dir) / PENDING_DIR
    for path in [*folder.glob("*.json"), *folder.glob(f"*{_APPROVED}")]:
        path.unlink(missing_ok=True)


def pid_alive(pid: object) -> bool:
    """Whether a process with this pid exists."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def answer(
    work_dir: str | Path,
    experiment: str,
    action: str,
    text: str = "",
    *,
    by: str | None = None,
) -> None:
    """Record the decision on a waiting experiment.

    `by` names why the host decided it for the user (`budget`, `stop`).
    """
    if action not in ("approve", "edit", "skip"):
        raise ValueError(f"unknown decision {action!r}: approve, edit or skip")
    folder = Path(work_dir) / PENDING_DIR
    if not (folder / f"{experiment}.json").exists():
        raise LookupError(f"experiment {experiment!r} is not waiting for a decision")
    decision = {"action": action, "text": text, **({"by": by} if by else {})}
    write_json(folder / f"{experiment}.answer.json", decision)


def gate(train_py: str | Path, *, timeout_s: float) -> str | None:
    """Hold an experiment at the user's controls before it runs.

    Returns None when it may run, else the message for the agent: the user
    skipped it, wants it changed, did not decide within `timeout_s`, stopped the
    session, or has kept it paused for `timeout_s`. The experiment then does not
    run and uses no budget. A pause that outlasts the gate goes on in the agent
    loop, which holds the agent's next turn until the user resumes: this call
    runs inside one of the agent's Bash calls, and those have a time limit.
    """
    path = Path(train_py).resolve()
    work_dir = path.parents[2]  # <work>/experiments_<id>/NNN_<name>/train.py
    message = _hold(work_dir, path, timeout_s)
    if message is not None and message != _GONE:
        entry = {"experiment": path.parent.name, "ts": time.time()}
        if message == _STOPPED:
            by = "stop"
        elif message == _from_user(_PAUSED):
            by = "pause"
        else:
            by = _skipped_by.pop(path.parent.name, None)
        with (work_dir / HELD_LOG).open("a") as f:
            f.write(json.dumps({**entry, **({"by": by} if by else {})}) + "\n")
    return message


def held(work_dir: str | Path, *, by: str | None = None, since: float = 0.0) -> int:
    """How many experiments the gate has held back in this work dir since `since`.

    `by` None counts those the user (or their rule) held back; `budget` and
    `stop` those the host skipped because the budget was used up or the fit
    stopped; `pause` those a long pause sent back to wait in the agent loop. A
    held experiment logs no record, so the agent loop counts the user's as the
    agent's progress too: a turn that ends on a skip is not a turn that did
    nothing.
    """
    return len(_held_entries(work_dir, by=by, since=since))


def held_experiments(
    work_dir: str | Path, *, by: str | None = None, since: float = 0.0
) -> set[str]:
    """The experiments `held` counts, each once.

    An experiment that waits longer than the gate does is held again each time
    the agent comes back to it, so `held` can count one experiment many times.
    """
    entries = _held_entries(work_dir, by=by, since=since)
    return {str(e["experiment"]) for e in entries if e.get("experiment")}


def _held_entries(work_dir: str | Path, *, by: str | None, since: float) -> list[dict]:
    """The entries of the held log for `by` since `since`."""
    try:
        lines = (Path(work_dir) / HELD_LOG).read_text().splitlines()
    except OSError:
        return []
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("by") == by and float(entry.get("ts") or 0) >= since:
            entries.append(entry)
    return entries


# Who skipped an experiment the gate just let go of, when not the user.
_skipped_by: dict[str, str] = {}


_STOPPED = (
    "The user stopped the session. Do not run more experiments; summarize your "
    "findings and stop."
)
_GONE = "The session host has stopped. Do not run more experiments; stop."
# Marks an experiment the user approved before a long pause sent it back.
_APPROVED = ".approved"
_PAUSED = (
    "I paused the session, so this experiment has not run. End your turn now "
    "without running anything else; you will be told when to continue."
)


def _owner_gone(control: dict) -> bool:
    """Whether the host that runs this fit has died (a pause would never end)."""
    owner = control.get("owner")
    return isinstance(owner, int) and not pid_alive(owner)


def _hold(work_dir: Path, path: Path, timeout_s: float) -> str | None:
    """The gate's wait: None when the experiment may run, else the message.

    A pause is waited out for `timeout_s`, then handed to the agent loop. The
    time for a decision starts when the user is asked, so a pause before it
    takes none of it; the whole wait still ends within twice `timeout_s`.
    """
    start = time.monotonic()
    said_paused = False
    # Approved, or approval turned off while it waited. A decision from a run of
    # the gate that a pause then sent back still stands.
    kept = work_dir / PENDING_DIR / f"{path.parent.name}{_APPROVED}"
    decided = kept.exists()
    while True:
        if stop_requested(work_dir):
            return _STOPPED
        control = read_control(work_dir)
        if _owner_gone(control):
            return _GONE
        if control.get("paused"):
            # Checked after an approval too: one given while paused waits for resume.
            if time.monotonic() > start + timeout_s:
                if decided:
                    kept.parent.mkdir(exist_ok=True)
                    kept.touch()
                return _from_user(_PAUSED)
            if not said_paused:
                print("[autofit] Paused by the user; waiting.", flush=True)
                said_paused = True
            time.sleep(_POLL_S)
            continue
        if decided or not control.get("approval"):
            kept.unlink(missing_ok=True)
            return None
        deadline = min(time.monotonic() + timeout_s, start + 1.75 * timeout_s)
        message = _ask(work_dir, path, deadline)
        if message is not None:
            return message
        decided = True


def _ask(work_dir: Path, train_py: Path, deadline: float) -> str | None:
    """Ask the user about one experiment and wait for the decision."""
    request = {**describe(train_py), "ts": time.time(), "pid": os.getpid()}
    folder = work_dir / PENDING_DIR
    folder.mkdir(exist_ok=True)
    request_path = folder / f"{request['experiment']}.json"
    answer_path = folder / f"{request['experiment']}.answer.json"
    answer_path.unlink(missing_ok=True)
    write_json(request_path, request)
    print("[autofit] Waiting for the user's decision on this experiment.", flush=True)
    try:
        while not answer_path.exists():
            if stop_requested(work_dir):
                return _STOPPED
            control = read_control(work_dir)
            if _owner_gone(control):
                return _GONE
            if not control.get("approval"):
                return None  # the user turned approval off while it waited
            if time.monotonic() > deadline:
                return (
                    "No decision from the user yet. Run the same command again "
                    "to keep waiting for it."
                )
            time.sleep(_POLL_S)
        decision = json.loads(answer_path.read_text())
    finally:
        request_path.unlink(missing_ok=True)
        answer_path.unlink(missing_ok=True)
    if stop_requested(work_dir):
        return _STOPPED  # the host skips what waits when the user stops
    text = str(decision.get("text") or "").strip()
    if decision.get("by"):
        _skipped_by[train_py.parent.name] = str(decision["by"])
    if decision.get("action") == "approve":
        return None
    if decision.get("action") == "edit":
        return _from_user(
            "I reviewed this experiment and want changes before it runs: "
            f"{text}\nChange {train_py} accordingly and run it again."
        )
    return _from_user(
        "I skipped this experiment"
        + (f": {text}" if text else "")
        + ". Do not run it; try a different idea, under a new number."
    )


def _from_user(text: str) -> str:
    """The user's decision, signed with the run's steering code when there is one.

    The agent follows only messages that carry the code (`core.agent._rules`); the
    agent loop hands the code to `run.py` in `STEER_CODE_ENV`.
    """
    code = os.environ.get(STEER_CODE_ENV)
    return f"Message from the user [{code}]: {text}" if code else text
