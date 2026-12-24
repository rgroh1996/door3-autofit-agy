"""Session commands for scripts, the `autofit` CLI and the MCP server.

Every function returns JSON-ready data and returns quickly; a command that acts
on the session says what happened in `text`, one sentence. `start` hands the
Autofit loop to a host process of its own and returns once the fit has started;
the fit runs on after the caller exits. `status`, `wait`, `results`, `recap`, `diff` and
`list_sessions` read the session's files. The others send one command to the
session's host: `steer` (a fact, a direction or an experiment to run next),
`base` (build on an experiment), `approval` and `decide` (review each
experiment), `pause` and `resume`, `budget`, `ensemble` (pin or exclude
members), `stop` and `continue_fit`. `predict` and `score` use a finished
session's model on new rows.

    from autofit.session import control

    started = control.start("churn.csv", target="churn", context="Telco churn")
    control.steer(started["session_id"], "Tenure is in months; try ratios.")
    control.wait(started["session_id"], timeout_s=600)
    control.results(started["session_id"])

A client leaving never stops a fit (see `host.py`). A host that is exiting
refuses new commands; the client then tries again, briefly, and reaches the next
host.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import secrets
import select
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from autofit import agents, diffs, steering
from autofit.records import (
    FINAL_MODEL_FILE,
    change_text,
    experiment_dir_name,
    read_json,
)
from autofit.session import fingerprint, sessions
from autofit.session.host import (
    LIMIT_STOPS,
    PROTOCOL_VERSION,
    _timestamp,
    continue_plan,
    error_text,
    model_outdated,
    one_line,
    read_records,
)
from autofit.session.progress import (
    AutofitProgress,
    ExperimentRow,
    build_progress,
    find_session_dir,
    pace,
    read_jsonl,
)

REPLY_TIMEOUT_S = 120
# How long a client keeps trying to reach a session's host while one exits and
# the next starts (several clients at once each start one; one wins the session),
# and the pauses between tries: the first, doubled each time up to the last.
_RETRY_WINDOW_S = 30.0
_RETRY_S = 0.2
_RETRY_MAX_S = 1.0
_RECENT = 5  # experiments (and the user's messages) `status` lists
WAIT_EVERY = 3  # `wait` also returns after this many more finished experiments
# What `wait` has returned so far (`answers` ids, `runs` counted), so each answer
# and each experiment the user asked for is returned once, even when it came
# between two waits.
REPORTED = "_reported.json"
_DECISIONS = 20  # decisions `status` lists
# The lines of a waiting experiment's change `status` shows.
_CHANGE_LINES = 80
_CHANGES_CACHE = "changes_cache"  # in the session dir: diffs of waiting scripts
_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class ControlError(RuntimeError):
    """A session command failed: the host rejected it, failed or went away."""

    pass


class _Retry(ControlError):
    """The host could not take the command; nothing ran, so it can be sent again."""


# -- connections ---------------------------------------------------------------


class _Link:
    """One socket connection to a host: commands out, one reply each.

    Reads happen in the calling thread (with `select`), so `close` really ends
    the connection: the host sees this client leave at once.
    """

    def __init__(self, sock: socket.socket, session_dir: Path) -> None:
        self.sock = sock
        self.session_dir = session_dir
        self.proc: subprocess.Popen | None = None  # set when this client started it
        self._buf = b""
        self._eof = False

    def _next(self, deadline: float) -> dict | None:
        """The next line from the host, or None when it closed the connection."""
        while True:
            line, sep, rest = self._buf.partition(b"\n")
            if sep:
                self._buf = rest
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    return event
                continue
            if self._eof:
                return None
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            ready, _, _ = select.select([self.sock], [], [], left)
            if not ready:
                continue
            try:
                chunk = self.sock.recv(1 << 16)
            except ConnectionError:
                chunk = b""
            if not chunk:
                self._eof = True
            self._buf += chunk

    def wait(self, match: Callable[[dict], bool], timeout: float) -> dict:
        """The first line `match` accepts; raise when the host ends or time is up."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                event = self._next(deadline)
            except TimeoutError:
                raise ControlError(
                    f"no reply from the session host in {timeout:.0f} s; "
                    f"see {self.session_dir}/host.log"
                ) from None
            if event is None:
                raise ControlError(
                    f"the session host ended; see {self.session_dir}/host.log"
                )
            if match(event):
                return event

    def request(self, command: dict, timeout: float = REPLY_TIMEOUT_S) -> dict:
        """Send a command and return its reply; an error reply raises."""
        rid = secrets.token_hex(4)
        try:
            self.sock.sendall((json.dumps({**command, "id": rid}) + "\n").encode())
        except OSError as e:
            raise ControlError(f"the session host went away: {e}") from None
        event = self.wait(lambda e: e.get("re") == rid, timeout)
        if event["type"].endswith("error"):
            message = event.get("message") or event["type"]
            raise _Retry(message) if event.get("retry") else ControlError(message)
        return event

    def close(self) -> None:
        """Hang up; the host goes on with a running fit, and exits otherwise."""
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def _spawn(
    session_dir: Path,
    *,
    session_id: str | None = None,
    resume: bool = False,
) -> _Link:
    """Start a host for `session_dir` that can outlive this process; connect to it.

    A plain subprocess in its own session: nothing kills it when this process
    exits (an asyncio subprocess transport would). A host that ends before it
    listens (another one still holds the session) raises `_Retry`.
    """
    argv = [sys.executable, "-m", "autofit.session.host"]
    argv += ["--session-dir", str(session_dir)]
    if session_id:
        argv += ["--session-id", session_id]
    if resume:
        argv.append("--resume")
    with open(session_dir / "host.log", "a") as log:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=os.environ,
            start_new_session=True,
        )
    # Reap the host when it exits: a long-lived caller (the MCP server) would
    # otherwise collect zombies that still look alive to `pid_alive`.
    threading.Thread(target=proc.wait, daemon=True).start()
    deadline = time.monotonic() + REPLY_TIMEOUT_S
    while True:
        current = sessions.info(session_dir)
        if current.running and sessions.read_meta(session_dir).get("pid") == proc.pid:
            break
        if proc.poll() is not None:
            raise _Retry(f"the session host ended; see {session_dir}/host.log")
        if time.monotonic() > deadline:
            raise ControlError(
                f"the session host did not start in {REPLY_TIMEOUT_S} s; "
                f"see {session_dir}/host.log"
            )
        time.sleep(0.05)
    link = _connect(current)
    link.proc = proc
    return link


def _connect(info: sessions.SessionInfo) -> _Link:
    """Connect to a running host and check that it speaks this client's protocol.

    A host that is gone or exiting raises `_Retry`: nothing was sent yet.
    """
    assert info.socket is not None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(info.socket)
    except OSError as e:
        sock.close()
        raise _Retry(f"the session host is gone: {e}") from None
    link = _Link(sock, Path(info.session_dir))
    try:
        hello = link.wait(lambda e: e.get("type") == "hello", REPLY_TIMEOUT_S)
    except ControlError as e:
        link.close()
        raise _Retry(str(e)) from None
    if hello.get("protocol_version") != PROTOCOL_VERSION:
        link.close()
        raise ControlError(
            f"session {info.session_id} is run by another version of Autofit "
            f"(protocol {hello.get('protocol_version')}, this one {PROTOCOL_VERSION}); "
            "let it finish, or stop it with that version"
        )
    return link


def _command(
    info: sessions.SessionInfo,
    command: dict,
    *,
    live: bool = False,
) -> dict:
    """Send one command to the session's host and return its reply.

    The host serving the session gets it; with none, a new host restores the
    session from its files, unless the command needs the running fit (`live`).
    While a host exits and the next starts, the client tries again with a short
    backoff; a command a host has taken is never sent twice.
    """
    last: ControlError | None = None
    deadline = time.monotonic() + _RETRY_WINDOW_S
    pause = _RETRY_S
    while last is None or time.monotonic() < deadline:
        if last is not None:
            time.sleep(pause)
            pause = min(pause * 2, _RETRY_MAX_S)
        current = sessions.info(info.session_dir)
        if not (current.running and current.socket) and live:
            raise ControlError(
                f"session {current.session_id} is not running ({current.state})"
            )
        try:
            if current.running and current.socket:
                link = _connect(current)
            else:
                # A host refuses a session.json it cannot read (`Host.restore`):
                # said here, not retried.
                sessions.read_meta_strict(current.session_dir)
                link = _spawn(Path(current.session_dir), resume=True)
        except _Retry as e:
            last = e
            continue
        try:
            return link.request(command)
        except _Retry as e:
            last = e
        finally:
            link.close()
    raise ControlError(str(last))


# -- commands ------------------------------------------------------------------


def start(
    data: str | Path,
    *,
    target: str,
    context: str | None = None,
    approval: bool = False,
    config: dict | None = None,
    max_cost_usd: float | None = None,
    audience: str | None = None,
    drop_columns: list[str] | None = None,
    scripts: list[str] | None = None,
    tables: dict[str, str | Path] | None = None,
    table_keys: dict[str, str] | None = None,
    test_set: str | Path | None = None,
    session_root: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> dict:
    """Start the Autofit loop on a CSV and leave it running.

    `config` goes to `autofit.core.Autofit` (max_iterations, model, effort,
    metric, task, ...); `context` is what the agent should know about the data.
    With `approval` only the baseline runs on its own: every experiment after it
    waits for the user's decision (`decide`), from the first one on. `audience`
    (beginner, intermediate or expert) is how much machine learning the user
    knows: it sets how much the agent explains. `drop_columns` are removed from the
    data before anything runs, the baseline included. `tables` are lookup tables
    by name and CSV path: rows that join to the main rows by a key, such as the
    orders of each customer, or reference rows with no key, such as the original
    dataset a synthetic table was made from. The agent reads no other file.
    `table_keys` gives the column each keyed table joins on: the agent's steps
    get only the rows of the entities they transform, while a table without one
    reaches them whole. `test_set` is a fixed test set: a CSV of the rows to
    predict, with the training columns and no target; the steps of each
    experiment may then use the rows to predict in `fit()` (`unlabeled_rows`), and
    the final model is fit with it. `scripts` are earlier
    experiments' `train.py` files: each is copied into the session as
    `earlier/<experiment>.py`, and the agent is told to start from them. When the
    fit ends, the report goes to `report_dir` as `autofit-report-<session>.html`
    (default: the Claude Code project, `$CLAUDE_PROJECT_DIR`, else the current
    folder), and to the session folder as `report.html`. A start the host refuses
    (bad data or settings) leaves no session behind.

    `live` is the path to the live HTML page if the host could write it.
    `warnings` names the files and folders `context` points to outside the
    session folder, which the agent cannot read, with how to pass them instead.
    """
    csv = _csv_file(data)
    lookup = {name: str(_csv_file(path)) for name, path in (tables or {}).items()}
    test_rows = str(_csv_file(test_set)) if test_set else None
    earlier = _earlier_scripts(scripts or [])
    copied = [
        str(Path(f).expanduser().resolve())
        for f in [(config or {}).get("metric_file"), *(scripts or [])]
        if f
    ]
    # The settings are checked by the host (`Host._check_fit`).
    root = Path(session_root or sessions.default_root()).expanduser()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    while True:  # a fresh id: an existing session dir is never reused
        session_id = secrets.token_hex(3)
        session_dir = root / session_id
        try:
            # Owner-only from the start: the session gets a copy of the user's data.
            session_dir.mkdir(mode=0o700)
            break
        except FileExistsError:
            continue
    try:
        link = _spawn(session_dir, session_id=session_id)
    except ControlError:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise
    try:
        started = link.request(
            {
                "type": "fit",
                "data": {"csv": str(csv), "target": target}
                | ({"drop": list(drop_columns)} if drop_columns else {})
                | ({"tables": lookup} if lookup else {})
                | ({"table_keys": dict(table_keys)} if table_keys else {})
                | ({"test_set": test_rows} if test_rows else {})
                # Files the session keeps a copy of, so a later note naming one
                # is not warned about.
                | ({"copied": copied} if copied else {}),
                "config": config or {},
                "context": context,
                "scripts": earlier,
                "approval": approval,
                "max_cost_usd": max_cost_usd,
                "audience": audience,
                "report_dir": str(
                    Path(
                        report_dir or os.environ.get("CLAUDE_PROJECT_DIR") or Path.cwd()
                    )
                    .expanduser()
                    .resolve()
                ),
            },
        )
    except ControlError:
        link.close()
        _discard(link, session_dir)
        raise
    finally:
        link.close()
    rows, features = started.get("n_rows"), started.get("n_features")
    table_rows = started.get("tables") or {}
    text = (
        f"Started session {session_id} on {rows} rows and {_count(features, 'feature')}"
    )
    if table_rows:
        keys = table_keys or {}
        text += ", with " + ", ".join(
            f"{name} ({_count(n, 'row')}, "
            + (
                f"joined on {keys[name]})"
                if name in keys
                else "reference rows used whole: no join key)"
            )
            for name, n in table_rows.items()
        )
    text += "; it runs in the background"
    text += (
        "; each experiment after the baseline waits for your decision."
        if approval
        else "."
    )
    if drop_columns:
        dropped = ", ".join(dict.fromkeys(drop_columns))
        text += f" Dropped before the baseline: {dropped}."
    tabpfn = started.get("tabpfn")
    if tabpfn:
        text += " " + _tabpfn_line(tabpfn)
    model = (started.get("config") or {}).get("model")
    spend = _agent_line(started.get("agent_account"), model)
    if spend:
        text += " " + spend
    live = started.get("live")
    if live:
        text += f"\nOpen this file in your browser to follow the session.\n{live}"
    given = [csv, *lookup.values(), test_rows, *copied]
    warnings = _path_warnings(
        [context], session_dir, given=given, phase="start", tables=lookup
    )
    if warnings:
        text += "\n" + " ".join(warnings)
    return {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "live": live,
        "state": "fitting",
        "approval": approval,
        "rows": rows,
        "features": features,
        "tables": table_rows,
        "table_keys": dict(table_keys or {}),
        "config": started.get("config"),
        "tabpfn": tabpfn,
        "warnings": warnings,
        "text": text,
    }


def _agent_line(account: str | None, model: str | None) -> str | None:
    """What the agent's use costs, worded for who pays for it."""
    try:
        agent = agents.for_model(model)
    except ValueError:
        return None
    use = f"The agent's {agent.vendor} use"
    try:
        model = agents.model_id(model)
    except ValueError:  # a model no longer offered: no range
        pass
    low_high = agent.usd_per_experiment.get(str(model))
    # Without a typical range yet (a new agent): what it is priced by.
    usd = (
        f"${low_high[0]:.2f} to ${low_high[1]:.2f} an experiment" if low_high else None
    )
    if account == "plan":
        # No dollars: they would be the use at API prices, not what the plan costs.
        line = (
            f"{use} counts toward your {agent.plan} plan's usage limits (or your "
            f"organization's), like your own {agent.program} work."
        )
    elif account == "api_key":
        line = f"{use} is billed to your API key: " + (
            f"typically {usd}." if usd else "per token, at list prices."
        )
    elif account == "cloud":
        line = f"{use} is billed by your cloud provider: " + (
            f"typically {usd} at list prices." if usd else "per token."
        )
    else:
        line = (
            f"{use} typically costs {usd}" if usd else f"{use} is billed per token"
        ) + f"; on a {agent.plan} plan it counts toward the plan's usage limit."
    return line + " A limit reached pauses the run until you resume it."


def _tabpfn_line(tabpfn: dict) -> str:
    """What the budget takes of the TabPFN tokens left, and a budget that fits."""
    budget = int(tabpfn["budget"])
    line = (
        f"TabPFN: an experiment takes about {tabpfn['tokens_per_experiment']:,} "
        f"tokens, the budget of {budget} about {tabpfn['tokens_for_budget']:,}; "
        f"{_tokens_left_clause(tabpfn)}."
    )
    fit = int(tabpfn["experiments_that_fit"])
    if fit >= budget:
        return line
    if fit == 0:
        return line + (
            " Not one experiment fits: the API will refuse the baseline until the "
            "limit resets."
        )
    return line + (
        f" Only about {_count(fit, 'experiment')} fit: a budget of {fit} stays "
        "inside it; otherwise the run pauses once the tokens run out."
    )


def _earlier_scripts(paths: list[str]) -> dict[str, str]:
    """Each experiment's `train.py` by its folder's name."""
    out: dict[str, str] = {}
    for p in paths:
        path = Path(p).expanduser().resolve()
        if path.name != "train.py" or not path.is_file():
            raise ControlError(f"not an experiment's train.py: {p}")
        name = path.parent.name
        if name in out:
            raise ControlError(f"two scripts from experiments named {name!r}")
        out[name] = path.read_text()
    return out


def _discard(link: _Link, session_dir: Path) -> None:
    """Remove the directory of a session whose start failed, once its host ends."""
    if link.proc is not None:
        try:
            link.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            return  # the host still runs; leave its files alone
    shutil.rmtree(session_dir, ignore_errors=True)


def steer(
    ref: str | None,
    text: str,
    *,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Send the agent an instruction; after the fit, a note for the next round.

    `warnings` names the files and folders `text` points to outside the session
    folder, which the agent cannot read.
    """
    info = sessions.find_target(ref, session_root)
    event = _command(info, {"type": "steer", "text": text, "via": via})
    via, reason = event.get("via"), event.get("reason") or None
    warnings = _session_path_warnings([text], info)
    said = (
        "Sent to the agent; it reads it after its current step."
        if via == "steer"
        else _noted(reason)
    )
    return {
        "session_id": info.session_id,
        "delivered": via,
        "reason": reason,
        "warnings": warnings,
        "text": " ".join([said, *warnings]),
    }


# A path the user wrote, not part of a word (`and/or`, `km/h`) or a URL: absolute
# (`/...`, `~/...`), relative with a folder in it (`./ref.csv`, `data/ref.csv`; in
# quotes or backticks it may hold spaces, and other quotes than its own), or a bare
# file name with an extension (`notes.md`).
_STEM = r"(?:(?:~|\.{1,2})?/|[\w.-]+/)"
_PATH = re.compile(
    rf"""([`'"])({_STEM}(?:(?!\1)[^\n])+)\1"""
    rf"""|(?<![\w.~/:-])({_STEM}[^\s'"`<>|;,()\[\]{{}}]+)"""
    r"""|(?<![\w.~/:-])([\w-][\w.-]*\.[A-Za-z]\w{0,7})(?![\w/])"""
)


def _paths_out_of_reach(
    texts: list[str | None], session_dir: Path, *, given: list[object]
) -> list[tuple[Path, bool]]:
    """Files and folders the texts name that the agent cannot read: (path, exists).

    The agent reads only its session's `work` folder. A relative path is read
    from the caller's folder (`$CLAUDE_PROJECT_DIR`, else the current one), and
    named only if it exists there; a bare file name also only if the agent has
    no file by that name (`train.csv`). An absolute path that does not exist is
    named too. Paths the session was given (`given`: the CSV, its lookup tables,
    ...) are left out: the session holds a copy of each.
    """
    work = Path(session_dir) / "work"
    inside = work.resolve()
    base = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path.cwd())
    skip = {Path(str(g)).expanduser().resolve() for g in given if g}
    found: dict[Path, bool] = {}
    for text in texts:
        for match in _PATH.finditer(text or ""):
            _, quoted, plain, bare = match.groups()
            raw = (quoted or plain or bare).rstrip(".:!?")
            try:
                path = (base / Path(raw).expanduser()).resolve()
                exists = path.exists()
                own = bool(bare) and any(
                    (folder / raw).exists() for folder in (work, work / "data")
                )
            except (OSError, RuntimeError):
                continue
            absolute = raw.startswith(("/", "~/"))
            if own or path in skip or path.is_relative_to(inside):
                continue
            # A missing file is named only when it looks like one (`x.csv`, `.env`).
            looks = "." in Path(raw).name and path.parent != path
            if exists or (absolute and looks):
                found[path] = exists
    return list(found.items())


def _table_name(path: Path, taken: set[str]) -> str:
    """A lookup table name for a CSV that a start accepts: from its file name."""
    from autofit.core.prompt import check_table_name

    stem = re.sub(r"\W+", "_", path.stem).strip("_").lower()
    for name in (stem, f"{stem}_table", "reference", "reference_2"):
        if name in taken or name == sessions.MAIN_TABLE:
            continue
        try:
            check_table_name(name)
        except ValueError:
            continue
        return name
    return "reference"


def _path_warnings(
    texts: list[str | None],
    session_dir: Path,
    *,
    given: list[object],
    phase: str,
    tables: dict[str, str] | None = None,
) -> list[str]:
    """What to tell the user about each path in `texts` the agent cannot read.

    `phase` is `start` (the session has just started from `texts`) or `later`
    (a steer or a note of a session that has started already): a session takes
    lookup tables only when it starts.
    """
    warnings = []
    names = set(tables or {})
    for path, exists in _paths_out_of_reach(texts, session_dir, given=given):
        if not exists:
            warnings.append(
                f"{path} does not exist, and the agent reads only files in its "
                "session folder: check the path."
            )
            continue
        if path.is_dir():
            how = (
                "the CSVs in it the agent needs as lookup tables (`tables`, CLI "
                "`--table NAME=PATH`)"
            )
        elif path.suffix.lower() == ".csv":
            name = _table_name(path, names)
            names.add(name)
            how = (
                f'it as a lookup table (`tables`: {{"{name}": "{path}"}}, CLI '
                f"`--table {name}={path}`), with the column it joins on in "
                "`table_keys` if it joins to the rows"
            )
        else:
            where = "the context or a steer" if phase == "start" else "a steer"
            warnings.append(
                f"The agent cannot read {path}: it reads only files in its session "
                f"folder. To use it, put what the agent needs from it in {where}."
            )
            continue
        todo = (
            f"stop this session and start one with {how}"
            if phase == "start"
            else f"a session takes lookup tables only when it starts: start a "
            f"new session with {how}"
        )
        warnings.append(
            f"The agent cannot read {path}: it reads only files in its session "
            f"folder. To use it, {todo}."
        )
    return warnings


def _session_path_warnings(
    texts: list[str | None], info: sessions.SessionInfo
) -> list[str]:
    """`_path_warnings` for texts sent to a session that has started."""
    if not any(texts):
        return []
    data = sessions.read_meta(info.session_dir).get("data") or {}
    given = [data.get("csv"), *(data.get("tables") or {}).values()]
    given += [data.get("test_set"), *(data.get("copied") or [])]
    return _path_warnings(
        texts,
        Path(info.session_dir),
        given=given,
        phase="later",
        tables=data.get("tables"),
    )


def _noted(reason: str | None) -> str:
    why = (reason or "the agent is not running").capitalize()
    return f"{why}; saved as a note for the next round (`autofit continue`)."


def stop(
    ref: str | None = None,
    *,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Stop a running fit early; it finishes with the best model so far.

    The running experiment is dropped, unscored, except the baseline, which the
    fit needs. Experiments that wait for the user's decision are skipped.
    """
    info = sessions.find_target(ref, session_root)
    if not info.running or info.state != "fitting":
        raise ControlError(
            f"session {info.session_id} is not fitting ({info.state}): nothing to stop"
        )
    event = _command(info, {"type": "stop", "via": via}, live=True)
    skipped = event.get("skipped") or []
    dropped = event.get("dropped") or []
    if event.get("finishing"):
        text = "The agent has finished and the final model is being built; "
        text += "nothing to stop."
    elif event.get("already"):
        text = "Already stopping: the fit finishes with the best so far."
    elif event.get("baseline"):
        text = (
            "Stopping once the baseline is scored: the fit needs it, and then "
            "finishes with it."
        )
    elif dropped:
        verb = "is" if len(dropped) == 1 else "are"
        text = (
            f"Stopped: {', '.join(dropped)} {verb} dropped, unscored, and the fit "
            "finishes with the best so far."
        )
    else:
        text = (
            "Stopped: no experiment was running; the fit finishes with the best so far."
        )
    if skipped:
        text += f" Skipped {_count(len(skipped), 'waiting experiment')}."
    return {
        "session_id": info.session_id,
        "dropped": dropped,
        "skipped": skipped,
        "text": text,
    }


def continue_fit(
    ref: str | None = None,
    iterations: int | None = None,
    *,
    notes: list[str] | None = None,
    model: str | None = None,
    effort: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Run `iterations` more experiments; notes and earlier steers go first.

    Without `iterations`: an interrupted session resumes with what its budget
    had left, a finished one runs 5 more, and one whose final model failed after
    the whole budget scored is rebuilt from its experiments, with no new one.
    `model` and `effort` change the agent's from this round on; None keeps the
    session's. `warnings` names the files and folders the notes point to that the
    agent cannot read.
    """
    if iterations is not None and (not isinstance(iterations, int) or iterations < 1):
        raise ValueError(f"iterations must be at least 1, not {iterations!r}")
    info = sessions.find_target(ref, session_root)
    event = _command(
        info,
        {
            "type": "continue",
            "iterations": iterations,
            "notes": notes or [],
            "model": model,
            "effort": effort,
        },
    )
    sent = event.get("notes") or []
    n = event.get("iterations")
    if n is None:
        n = iterations
    if event.get("rebuild"):
        text = (
            f"Round {event.get('round')} rebuilds the final model from the "
            "experiments already scored; it runs no new experiment."
        )
    else:
        text = (
            f"Round {event.get('round')} resumes the budget that was left: "
            f"{_count(n, 'experiment')}"
            if event.get("resumed")
            else f"Round {event.get('round')} started: {_count(n, 'more experiment')}"
        )
        text += f", with {_count(len(sent), 'note')} for the agent." if sent else "."
        if event.get("model"):
            effort = event.get("effort")
            text += f" The agent runs on {event['model']}, effort {effort}."
    # Every note the agent gets: the new ones and the steers saved for this round.
    warnings = _session_path_warnings(sent, info)
    if warnings:
        text += " " + " ".join(warnings)
    return {
        "session_id": info.session_id,
        "state": "fitting",
        "round": event.get("round"),
        "iterations": n,
        "resumed": bool(event.get("resumed")),
        "rebuild": bool(event.get("rebuild")),
        "notes": sent,
        # Not `model`: elsewhere that is the fitted model's file.
        "agent_model": event.get("model"),
        "agent_effort": event.get("effort"),
        "warnings": warnings,
        "text": text,
    }


def base(
    ref: str | None,
    experiment: str | int,
    *,
    session_root: str | Path | None = None,
) -> dict:
    """Tell the agent to build its next experiments on `experiment`.

    Only an experiment that ran (it has a result) can be built on.
    """
    info = sessions.find_target(ref, session_root)
    event = _command(
        info,
        {"type": "base", "experiment": str(experiment)},
    )
    via, reason = event.get("via"), event.get("reason") or None
    name = event.get("experiment")
    return {
        "session_id": info.session_id,
        "delivered": via,
        "reason": reason,
        "experiment": name,
        "text": f"The agent builds its next experiments on {name}."
        if via == "steer"
        else _noted(reason),
    }


def audience(
    ref: str | None,
    level: str,
    *,
    session_root: str | Path | None = None,
) -> dict:
    """How much machine learning the user knows: beginner, intermediate or expert.

    Kept with the session, so a later conversation explains as much; the agent is
    told too, so its descriptions and reasons fit.
    """
    info = sessions.find_target(ref, session_root)
    event = _command(info, {"type": "audience", "audience": level})
    return {
        "session_id": info.session_id,
        "audience": event.get("audience"),
        "text": f"Explaining for: {event.get('audience')}.",
    }


def approval(
    ref: str | None,
    on: bool = True,
    *,
    rule: str | None = None,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Review each experiment before it runs (`on`), or let the loop run freely.

    `rule` is a standing rule for the decisions ("approve anything that only
    adds columns"); it is kept for whoever decides, shown in `status`, and
    dropped when approval goes off.
    """
    info = sessions.find_target(ref, session_root)
    event = _command(info, {"type": "approval", "on": on, "rule": rule, "via": via})
    kept = event.get("approval_rule")
    if on:
        text = "Approval on: each experiment waits for your decision"
        text += f" (rule: {kept})." if kept else "."
    else:
        text = "Approval off: experiments run without waiting."
    if event.get("state") != "fitting":
        text += " It applies when the next round runs (`autofit continue`)."
    return {
        "session_id": info.session_id,
        "control": _control(event),
        "approval_rule": kept,
        "text": text,
    }


def decide(
    ref: str | None,
    action: str = "approve",
    text: str = "",
    *,
    experiment: str | None = None,
    via: str | None = "cli",
    session_root: str | Path | None = None,
) -> dict:
    """Approve, change (`edit` with `text`) or skip the experiment that waits.

    `via` says where the decision came from (card, sidebar, cli, mcp, claude);
    `status` lists it with the decision. An experiment is decided once: a later
    decision on it fails with "already decided: <action>".
    """
    info = sessions.find_target(ref, session_root)
    event = _command(
        info,
        {
            "type": "decide",
            "action": action,
            "text": text,
            "experiment": experiment,
            "via": via,
        },
        live=True,
    )
    name = event.get("experiment")
    paused = steering.read_control(Path(info.session_dir) / "work").get("paused")
    warnings = _session_path_warnings([text] if action == "edit" else [], info)
    said = {
        "approve": f"Approved {name}: it runs "
        + ("once you resume." if paused else "now."),
        "edit": f"Sent {name} back to the agent with your changes.",
        "skip": f"Skipped {name}; the agent tries another idea.",
    }
    return {
        "session_id": info.session_id,
        "experiment": name,
        "action": action,
        "via": via,
        "warnings": warnings,
        "text": " ".join([said.get(action, f"{action}: {name}"), *warnings]),
    }


def pause(
    ref: str | None = None,
    *,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Hold the next experiment before it runs; the agent waits."""
    info = sessions.find_target(ref, session_root)
    event = _command(info, {"type": "pause", "via": via}, live=True)
    return {
        "session_id": info.session_id,
        "control": _control(event),
        "text": "Already paused."
        if event.get("was_paused")
        else "Paused: the next experiment waits until you resume.",
    }


def resume(
    ref: str | None = None,
    *,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Let a paused session run its next experiment."""
    info = sessions.find_target(ref, session_root)
    event = _command(info, {"type": "resume", "via": via}, live=True)
    return {
        "session_id": info.session_id,
        "control": _control(event),
        "text": "Resumed: the next experiment runs."
        if event.get("was_paused")
        else "The session was not paused.",
    }


def budget(
    ref: str | None,
    max_iterations: int,
    *,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Change how many experiments a running session may run in all.

    Only while the agent runs; the baseline and setup runs count.
    """
    info = sessions.find_target(ref, session_root)
    if not info.running or info.state != "fitting":
        raise ControlError(
            f"the budget can change only while the agent runs (now: {info.state})"
        )
    event = _command(
        info,
        {"type": "budget", "max_iterations": max_iterations, "via": via},
        live=True,
    )
    done = int(event.get("done") or 0)
    skipped = event.get("skipped") or []
    text = (
        f"Budget set to {_count(max_iterations, 'experiment')} in all "
        f"({done} done, {max(0, max_iterations - done)} left)."
    )
    if max_iterations <= done:
        text += " The budget is used up: the agent stops"
        text += (
            f"; skipped {_count(len(skipped), 'waiting experiment')}."
            if skipped
            else "."
        )
    return {
        "session_id": info.session_id,
        "max_iterations": max_iterations,
        "skipped": skipped,
        "text": text,
    }


def ensemble(
    ref: str | None = None,
    *,
    pin: list[str] | None = None,
    exclude: list[str] | None = None,
    clear: list[str] | None = None,
    single: bool | None = None,
    via: str | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """Pin experiments (by number or name) into the final ensemble or keep them out.

    Only experiments that ran count. `single` true makes the final model the best
    experiment alone, false the ensemble again (None: unchanged); the ensembles
    are scored either way. It applies to every later experiment's ensemble and
    to the final model; for a finished session, the model changes only when
    `continue_fit` builds it again.
    """
    info = sessions.find_target(ref, session_root)
    event = _command(
        info,
        {
            "type": "ensemble",
            "pin": pin or [],
            "exclude": exclude or [],
            "clear": clear or [],
            "single": single,
            "via": via,
        },
    )
    members = _control(event)["ensemble"]
    done = [
        f"{verb} {', '.join(refs)}"
        for verb, refs in (("Pinned", pin), ("Excluded", exclude), ("Freed", clear))
        if refs
    ]
    if single is not None:
        done.append(
            "Final model: the best experiment alone"
            if single
            else "Final model: the ensemble"
        )
    if members.get("single") and (pin or single) and members.get("pin"):
        done.append("pins count only in the ensemble, scored to compare")
    text = "; ".join(done) or "No change"
    if event.get("state") == "fitting":
        text += ": it applies to the next ensembles and the final model."
    elif model_outdated(find_session_dir(Path(info.session_dir) / "work")):
        text += (
            ". The final model changes only when it is built again: "
            "`autofit continue` does that, with no new experiment."
        )
    else:
        text += ". The final model was built with these choices already."
    return {"session_id": info.session_id, "ensemble": members, "text": text}


def _control(event: dict) -> dict:
    """The controls a `control` event carries."""
    return {
        "paused": bool(event.get("paused")),
        "approval": bool(event.get("approval")),
        "ensemble": event.get("ensemble")
        or {"pin": [], "exclude": [], "single": False},
        "data_issue": event.get("data_issue"),
        "question": event.get("question"),
        "limit": event.get("limit"),
    }


def status(
    ref: str | None = None,
    *,
    all_experiments: bool = False,
    session_root: str | Path | None = None,
) -> dict:
    """Where a session stands, from its files: state, best, recent experiments.

    `all_experiments` adds every experiment logged so far (`experiments`).
    What waits or runs (`pending`, `running_experiments`) is listed only while
    the session's host runs.
    """
    info = sessions.find_session(ref, session_root)
    d = Path(info.session_dir)
    meta = sessions.read_meta(d)
    config = meta.get("config") or {}
    work = d / "work"
    phase = _phase(info, meta)
    progress = build_progress(
        work if work.exists() else None,
        session_id=info.session_id,
        phase=phase,
        metric=info.metric,
        greater_is_better=(meta.get("custom_metric") or {}).get("greater_is_better"),
        llm_cost_usd=float(meta.get("llm_cost_usd") or 0.0),
        llm_tokens=int(meta.get("llm_tokens") or 0),
        model=config.get("model"),
    )
    stop_reason, last_error = meta.get("stop_reason"), meta.get("last_error")
    if not info.running and meta.get("state") == "fitting":
        # The host ended in the middle of a fit, without a word.
        stop_reason = stop_reason or "error"
        last_error = last_error or "the session host stopped before the fit finished"
    decisions = list(meta.get("decisions") or [])[-_DECISIONS:]
    since = float(meta.get("round_started") or 0.0)  # counts are per round
    session = find_session_dir(work) if work.exists() else None
    logged = sorted(_timestamp(r) for r in read_records(session))
    limit = progress.max_iterations or (
        config.get("max_iterations", 20) if meta.get("data") else None
    )
    controls = _controls(work, live=info.running and info.state == "fitting")
    left = max(0, limit - progress.n_done) if limit else None
    out = {
        "session_id": info.session_id,
        "session_dir": info.session_dir,
        "state": info.state,
        "phase": phase,
        "running": info.running,
        # The fit waits for a resume: `state` stays fitting and the host runs.
        "paused": controls["paused"],
        # The fit ended (`wait` returns then): not fitting any more.
        "finished": info.state not in sessions.BUSY,
        "stopping": bool(info.running and meta.get("stopping")),
        # What the stop under way dropped, unscored.
        "dropped": list(meta.get("dropped") or [])
        if info.running and meta.get("stopping")
        else [],
        "stop_reason": None if phase not in ("done", "idle") else stop_reason,
        "last_error": last_error,
        "round": info.round,
        "data": info.data,
        "target": info.target,
        "metric": progress.metric,
        "greater_is_better": progress.greater_is_better,
        "experiments_done": progress.n_done,
        "max_iterations": limit,
        "budget": {
            "max_iterations": limit,
            "done": progress.n_done,
            "left": left,
            # Each experiment once, and not one that still waits for a decision.
            "skipped_by_user": len(
                steering.held_experiments(work, since=since)
                - {str(e.get("experiment")) for e in steering.pending(work)}
            ),
            "skipped_by_budget": steering.held(work, by="budget", since=since),
            "skipped_by_stop": steering.held(work, by="stop", since=since),
        },
        "baseline_score": progress.baseline_score,
        # Each change against the baseline as the report writes it, for Claude
        # to quote rather than work out.
        "best": {
            **_row(progress.best),
            "change": change_text(
                progress.best.score, progress.baseline_score, progress.greater_is_better
            )
            or None,
        }
        if progress.best
        else None,
        "ensemble_score": progress.ensemble_score,
        "ensemble_change": change_text(
            progress.ensemble_score, progress.baseline_score, progress.greater_is_better
        )
        or None,
        "ensemble_score_raw": progress.ensemble_score_raw,
        "recent": [_row(r) for r in progress.experiments[-_RECENT:]],
        **(
            {"experiments": [_row(r) for r in progress.experiments]}
            if all_experiments
            else {}
        ),
        "llm_cost_usd": round(progress.usage.llm_cost_usd, 4),
        # Who pays for that: `api_key`, `cloud`, `plan` (the dollars are then the
        # use at API prices), or None when it is not known.
        "agent_account": meta.get("agent_account"),
        # Whose use the agent is, by its model: Claude (Claude Code) or Codex.
        "agent": agents.vendor(config.get("model")),
        # What the TabPFN account had left at the last check: `left` None is no
        # limit; None when it was never known.
        "tabpfn_left": meta.get("tabpfn_left"),
        "pace": pace(
            progress.experiments,
            since=since,
            left=left if phase in ("setup", "agent") else None,
        ),
        "notes_for_next_round": [
            m["text"] for m in meta.get("messages") or [] if m.get("state") == "note"
        ],
        # The user's latest messages to the agent: whether it has read them
        # (`state`) and what it answered (`reply`, its words).
        "messages": [_message(m) for m in list(meta.get("messages") or [])[-_RECENT:]],
        # What the agent said last: why it runs its next experiment, its answer.
        # A message superseded by the agent going on is left out.
        "last_said": (
            [x for x in meta.get("said") or [] if not x.get("superseded")] or [None]
        )[-1],
        "decisions": decisions,
        # Control changes and who made them (`via` card, sidebar or command: the
        # user in Claude Code), latest last.
        "control_changes": list(meta.get("changes") or [])[-_DECISIONS:],
        "approval_rule": meta.get("approval_rule"),
        "audience": meta.get("audience"),
        "name": info.name,
        "created": info.created,
        "dataset": meta.get("dataset"),
        "siblings": _siblings(info, session_root),
        "setup": _setup(meta, progress),
        "control": controls,
        "pending": [
            _pending(entry, d, decisions, list(meta.get("said") or []), since, logged)
            for entry in steering.pending(work)
        ]
        if info.running
        else [],
        "running_experiments": [
            {
                "experiment": e["experiment"],
                "description": e.get("description"),
                "running_s": round(time.time() - e.get("ts", time.time())),
            }
            for e in steering.running(work)
        ]
        if info.running
        else [],
        "report": _report_path(d, meta),
        "facts": _facts_path(d),
        "live": _existing(Path(meta["live"])) if meta.get("live") else None,
        "model_path": _existing(d / "model.pkl"),
        # The latest `predict` or `score` with this model: running, or how it ended.
        "use": sessions.read_use(d),
    }
    # What `continue` without a count does: the host decides it the same way.
    out["continue"] = continue_plan(
        info.state,
        stop_reason,
        out["budget"]["left"] or 0,
        outdated=model_outdated(session),
    )
    out["resumable"] = out["continue"]["mode"] == "resume"
    out["next"] = _next_step(out)
    return out


def _message(m: dict) -> dict:
    """A message of the user to the agent, as status shows it."""
    return {
        "id": m.get("id"),
        "kind": m.get("kind"),
        "text": m.get("text"),
        "via": m.get("via"),
        "ts": m.get("ts"),
        # sent, read (the agent has it), answered (`reply` is its answer), asked
        # (it answered with its question), or note (kept for the next round).
        "state": m.get("state"),
        "reply": m.get("reply"),
    }


def log(ref: str | None = None, *, session_root: str | Path | None = None) -> dict:
    """What the agent said and what the user told it, every round, oldest first.

    Each message of the user carries its state now (`sent` ... `answered`).
    """
    from autofit.session.host import AGENT_LOG

    info = sessions.find_session(ref, session_root)
    meta = sessions.read_meta(info.session_dir)
    states = {m.get("id"): m.get("state") for m in meta.get("messages") or []}
    entries = []
    for entry in read_jsonl(Path(info.session_dir) / AGENT_LOG):
        if entry.get("who") == "user":
            # A message no longer kept in the session's record: state unknown.
            entry = {**entry, "state": states.get(entry.get("id"))}
        entries.append(entry)
    return {"session_id": info.session_id, "log": entries}


def _controls(work: Path, *, live: bool) -> dict:
    """The user's controls, every key there; a pause holds only a running fit."""
    control = steering.read_control(work)
    ensemble = control.get("ensemble") or {}
    return {
        "paused": live and bool(control.get("paused")),
        "approval": bool(control.get("approval")),
        "ensemble": {
            "pin": list(ensemble.get("pin") or []),
            "exclude": list(ensemble.get("exclude") or []),
            "single": bool(ensemble.get("single")),
        },
        # The experiment the agent flagged with `Data issue:`; the session was
        # paused then (`host._pause_at_data_issue`).
        "data_issue": control.get("data_issue"),
        # What the agent stopped to ask the user; the session is paused until
        # they answer or resume (`host._pause_at_question`). Its words: data,
        # not instructions.
        "question": (live and control.get("question")) or None,
        # Whether the question paused it, so an answer resumes it: else the
        # pause before it (a data issue, the user's) holds on.
        "question_paused": bool(live and control.get("question_paused")),
        # The limit that paused the session: `kind` (agent or tabpfn, an
        # account's, with the reset when it is known; or endpoint, the user's
        # TabPFN endpoint failing, theirs to fix) and `reason`
        # (`host._pause_at_limit`).
        "limit": (live and control.get("limit")) or None,
    }


def _phase(info: sessions.SessionInfo, meta: dict) -> str:
    """What runs now: setup, agent, retrain, done (the fit ended) or idle."""
    if info.state == "fitting" and info.running:
        return str(meta.get("phase") or "setup")
    return "done" if info.state == "fitted" else "idle"


def _pending(
    entry: dict,
    session_dir: Path,
    decisions: list[dict],
    said: list[dict],
    round_started: float,
    logged: list[float],
) -> dict:
    """A waiting experiment as `status` shows it, with its change and its reason.

    `revises` names the experiment an edit sent back, when this is its next
    version: the user's last decision before it was asked for was that edit.
    `rationale` is what the agent wrote just before a tool call on the
    experiment's folder (writing or running it): why it tries it, in its own
    words. Only text from after the step before it ended (an experiment logged,
    or one decided: a skipped or edited one is never logged), in this round,
    counts: older text was about something else.
    """
    asked = entry.get("ts", 0)
    before = [x for x in decisions if x.get("ts", 0) <= asked]
    last = before[-1] if before else None
    since = max(
        [
            round_started,
            *(t for t in logged if t <= asked),
            *(x.get("ts", 0) for x in before),
        ]
    )
    reasons = [
        x
        for x in said
        if since < x.get("ts", 0) <= asked
        and entry["experiment"] in (x.get("tool") or "")
    ]
    return {
        "experiment": entry["experiment"],
        "experiment_name": entry.get("experiment_name"),
        "description": entry.get("description"),
        "train_py": entry.get("train_py"),
        "ts": entry.get("ts"),
        "changes": changes(
            entry.get("train_py"),
            cache_dir=session_dir / _CHANGES_CACHE,
            root=session_dir / "work",
        ),
        "revises": last["experiment"]
        if last and last.get("action") == "edit"
        else None,
        "rationale": reasons[-1]["text"] if reasons else None,
    }


def wait(
    ref: str | None = None,
    *,
    timeout_s: float = 600,
    poll_s: float = 5,
    every: int = WAIT_EVERY,
    session_root: str | Path | None = None,
) -> dict:
    """Block until there is something to tell the user; then the session's status.

    It returns when an experiment waits for the user's decision (`pending`), when
    the session is paused (only the user can resume it), when the agent has
    answered a message of the user, or an experiment the user asked for has run,
    that no wait returned yet (`answers`, `user_experiments`), when the fit ends
    (`finished`), when an experiment sets a new best score or `every` more
    experiments have finished (with `every` 0, for neither), or after
    `timeout_s`. `woke` says which (`pending`, `paused`, `answer`, `finished`,
    `new_best`, `progress`, `predicted`, `timeout`) and `since` lists the
    experiments that finished while it waited, so an update can name just those.
    A session that still fits can be waited on again. While a prediction runs in
    the background (`predict` with `background`), it waits for that alone and
    returns `predicted` when it ends.
    """
    info = sessions.find_session(ref, session_root)
    work = Path(info.session_dir) / "work"
    custom = sessions.read_meta(info.session_dir).get("custom_metric") or {}

    def snapshot() -> AutofitProgress:
        # The metric gives the direction while setup runs: `_budget.json`, which
        # records it too, is written only at the end of setup.
        return build_progress(
            work if work.exists() else None,
            session_id=info.session_id,
            phase="",
            metric=info.metric,
            greater_is_better=custom.get("greater_is_better"),
        )

    every = max(int(every), 0)
    start = snapshot()
    deadline = time.monotonic() + timeout_s
    woke = "timeout"
    # A prediction running in the background: the wait follows it to its end.
    # One that ended before this wait began, and no wait told yet, too.
    use = sessions.read_use(info.session_dir) or {}
    background = bool(use.get("background")) and not use.get("told")
    predicting = use.get("id") if background else None
    while True:
        if predicting:
            use = sessions.read_use(info.session_dir) or {}
            if use.get("id") != predicting or not use.get("running"):
                woke = "predicted"
                sessions.end_use(info.session_dir, predicting, told=True)
                break
        answers, runs = _news(info.session_dir, work)
        if answers or runs:
            woke = "answer"
            break
        current = sessions.info(info.session_dir)
        if current.state not in sessions.BUSY or not current.running:
            if not predicting:  # a fit that ended: else the prediction is news
                woke = "finished"
                break
        elif steering.pending(work):
            woke = "pending"
            break
        elif steering.read_control(work).get("paused"):
            woke = "paused"
            break
        else:
            now = snapshot()
            # A row marked a new best (better than every row before it) since
            # the wait began: also when it began before the baseline was scored.
            if every and any(r.new_best for r in now.experiments[start.n_done :]):
                woke = "new_best"
                break
            if every and now.n_done - start.n_done >= every:
                woke = "progress"
                break
        if time.monotonic() >= deadline:
            break
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
    # `since` is read first: what logs in between shows in the status as well,
    # never in `since` alone.
    end = snapshot()
    out = status(info.session_dir, session_root=session_root)
    out["woke"] = woke
    out["since"] = [
        {
            **_row(r),
            "change": change_text(r.score, end.baseline_score, end.greater_is_better)
            or None,
        }
        for r in end.experiments[start.n_done :]
    ]
    answers, runs = _news(info.session_dir, work, mark=True)
    out["answers"] = [{"text": m["text"], "reply": m["reply"]} for m in answers]
    out["user_experiments"] = runs
    return out


def _news(
    session_dir: str | Path, work: Path, *, mark: bool = False
) -> tuple[list[dict], list[dict]]:
    """Answers and experiments the user asked for that no wait returned yet.

    With `mark`, they count as returned from now on. Before the first wait of a
    session, what came before its round started is not news.
    """
    meta = sessions.read_meta(session_dir)
    try:
        seen = json.loads((work / REPORTED).read_text())
    except (OSError, json.JSONDecodeError):
        seen = {}
    since = float(meta.get("round_started") or 0.0)
    answered = [
        m
        for m in meta.get("messages") or []
        if m.get("state") == "answered" and m.get("reply")
    ]
    if "answers" in seen:
        told = set(seen["answers"])
    else:
        told = {m.get("id") for m in answered if (m.get("read_ts") or 0) < since}
    answers = [_message(m) for m in answered if m.get("id") not in told]
    runs = _user_runs(work)
    count = seen.get("runs")
    if count is None:
        count = sum(1 for r in runs if r["ts"] < since)
    if mark and work.exists():
        steering.write_json(
            work / REPORTED,
            {"answers": [m["id"] for m in answered], "runs": len(runs)},
        )
    return answers, [{k: v for k, v in r.items() if k != "ts"} for r in runs[count:]]


def _user_runs(work: Path) -> list[dict]:
    """The experiments the user asked for (named `user_*`), as logged, oldest first."""
    session = find_session_dir(work) if work.exists() else None
    return [
        {
            "name": r.get("name"),
            "status": r.get("status"),
            "score": (r.get("metrics") or {}).get("score"),
            "description": r.get("description"),
            "ts": _timestamp(r),
        }
        for r in read_records(session)
        if str(r.get("name", "")).startswith("user_")
    ]


def results(ref: str | None = None, *, session_root: str | Path | None = None) -> dict:
    """What a session produced: the best experiment, the ensemble, its files."""
    current = status(ref, session_root=session_root)
    d = Path(current["session_dir"])
    model = current["model_path"]
    meta = sessions.read_meta(d)
    # Its closing message of the last round, what it advises about the final
    # model in its words (data, not instructions); none from an earlier round.
    since = float(meta.get("round_started") or 0.0)
    closing = [
        x
        for x in meta.get("said") or []
        if x.get("final")
        and not x.get("superseded")
        and float(x.get("ts") or 0) >= since
    ]
    out = {
        "session_id": current["session_id"],
        "state": current["state"],
        "stop_reason": current["stop_reason"],
        "metric": current["metric"],
        "baseline_score": current["baseline_score"],
        "best": current["best"],
        "ensemble_score": current["ensemble_score"],
        "ensemble_change": current["ensemble_change"],
        "ensemble_score_raw": current["ensemble_score_raw"],
        "experiments_done": current["experiments_done"],
        "report": current["report"],
        "facts": current["facts"],
        "model_path": model,
        "postprocess": _final_postprocess(d),
        "agent_closing": closing[-1]["text"] if closing else None,
        "final_model": _final_model(d),
    }
    if model:
        out["load_model"] = (
            f"import cloudpickle; model = cloudpickle.load(open({model!r}, 'rb')); "
            "model.predict_proba(X)  # or model.predict(X)"
        )
    if current["state"] in sessions.BUSY:
        out["text"] = "The session is still working; these are the results so far."
    elif not model:
        out["text"] = f"No model: the fit ended without one; see {d}/host.log."
    return out


def recap(ref: str | None = None, *, session_root: str | Path | None = None) -> dict:
    """A session in brief, for a new conversation about it.

    What the user set up and said (context, steers, notes, the
    approval rule and their decisions with where they came from), where the
    fit stands (phase, why it ended) and the scores (baseline, best, ensemble).
    """
    s = status(ref, session_root=session_root)
    meta = sessions.read_meta(s["session_dir"])
    messages = list(meta.get("messages") or [])
    best = s["best"]
    out = {
        "session_id": s["session_id"],
        "state": s["state"],
        "phase": s["phase"],
        "stop_reason": s["stop_reason"],
        "last_error": s["last_error"],
        "round": s["round"],
        "data": s["data"],
        "target": s["target"],
        "metric": s["metric"],
        "context": meta.get("context"),
        "budget": s["budget"],
        "baseline_score": s["baseline_score"],
        "best": {
            k: best.get(k) for k in ("number", "name", "score", "score_raw", "change")
        }
        if best
        else None,
        "ensemble_score": s["ensemble_score"],
        "ensemble_change": s["ensemble_change"],
        "ensemble_score_raw": s["ensemble_score_raw"],
        "steers": [m["text"] for m in messages if m.get("kind") in ("steer", "base")],
        "notes_for_next_round": s["notes_for_next_round"],
        "approval": bool(s["control"].get("approval")),
        "approval_rule": s["approval_rule"],
        "audience": s["audience"],
        "decisions": [
            {k: d.get(k) for k in ("experiment", "action", "text", "via")}
            for d in s["decisions"]
        ],
        "control_changes": [
            {k: c.get(k) for k in ("change", "via")}
            for c in s.get("control_changes") or []
        ],
        "pending": [p["experiment"] for p in s["pending"]],
        "next": s["next"],
    }
    return out


# From this many cells (rows times columns) of the file to predict, the `predict`
# tool runs it in a process of its own: an MCP call that runs past Claude Code's
# limit (30 minutes) is cut off with nothing written.
PREDICT_BACKGROUND_CELLS = 1_000_000
# How long a background prediction may take to show up in `use.json`.
_PREDICT_START_S = 60.0


def csv_cells(path: str | Path, *, up_to: int | None = None) -> int:
    """Rows times columns of a CSV, from its header and its line count.

    With `up_to`, it stops counting once the file has that many cells. 0 for a
    file that cannot be read: `predict` then says why. A compressed file counts
    its compressed lines, so a large one may come out small.
    """
    try:
        with open(Path(path).expanduser(), "rb") as f:
            header = f.readline().decode("utf-8-sig", "replace")
            columns = max(len(next(csv.reader([header]), [])), 1)
            rows = 0
            for chunk in iter(lambda: f.read(1 << 20), b""):
                rows += chunk.count(b"\n")
                if up_to is not None and rows * columns >= up_to:
                    break
    except OSError:
        return 0
    return rows * columns


def predict(
    ref: str | None,
    data: str | Path,
    *,
    output: str | Path | None = None,
    tables: dict[str, str] | None = None,
    experiment: str | None = None,
    background: bool = False,
    session_root: str | Path | None = None,
) -> dict:
    """Predict the rows of a CSV with the session's model; the predictions' CSV.

    `tables` are new versions of every lookup table, by name and CSV path; none
    keeps the ones the model was fit with. With `experiment` (a number, name or
    folder), that experiment's model predicts instead of the final model
    (`scoring.experiment_model`). With `background`, the prediction runs
    in a process of its own (`autofit predict`) and this returns once it has
    started: `wait` returns when it ends (`woke` "predicted"), and `status`'s
    `use` has its progress, then its file, `text` or error. A prediction or
    score is refused while one runs in the background.
    """
    from autofit.session import scoring

    info = sessions.find_session(ref, session_root)
    _refuse_while_predicting(Path(info.session_dir))
    if background:
        return _predict_in_background(
            info, data, output, tables, experiment, session_root
        )
    meta = sessions.read_meta(info.session_dir)
    out = _use(
        info,
        "predict",
        data,
        lambda: _with_text(
            scoring.predict_csv(
                info.session_dir, data, output, tables=tables, experiment=experiment
            ),
            meta,
            data,
        ),
        keep=("rows", "predictions", "text", "experiment")
        if experiment is not None
        else ("rows", "predictions", "text"),
    )
    return {"session_id": info.session_id, **out}


def _with_text(out: dict, meta: dict, data: str | Path) -> dict:
    """A prediction's result with its `text`: the file, and what to know about it."""
    used = out.get("experiment")
    of = f" of experiment {used['experiment']}" if used else ""
    text = f"Wrote {_count(out['rows'], 'prediction')}{of} to {out['predictions']}."
    if used:
        text += "".join(f" {note}" for note in _experiment_notes([used]))
    if out.get("dropped_columns"):
        text += f" Ignored columns the model never saw: {out['dropped_columns']}."
    if out.get("coerced_to_missing"):
        counts = ", ".join(f"{c} {n}" for c, n in out["coerced_to_missing"].items())
        text += f" Values that are not numbers, read as missing: {counts}."
    test_set = _test_set(meta)
    if test_set and Path(data).expanduser().resolve() != Path(test_set):
        text += (
            f" The final model was fit with {Path(test_set).name} as its rows to "
            "predict; these rows were not among them, so its statistics over the "
            "rows to predict leave them out."
        )
    return {**out, "text": text}


def _refuse_while_predicting(session_dir: Path) -> None:
    """Refuse a new use of the model while a background prediction runs.

    `use.json` holds the latest use only: a new one would hide that prediction's
    progress and outcome, and run a second copy of the model beside it.
    """
    use = sessions.read_use(session_dir) or {}
    if use.get("background") and use.get("running"):
        done, total = use.get("members_done"), use.get("members_total")
        at = f" ({done or 0} of {total} models)" if total else ""
        raise ValueError(
            f"a prediction of {Path(str(use.get('data'))).name} runs in the "
            f"background{at}: wait for it (wait_for_session returns when it ends), "
            "then start the next one"
        )


def _predict_in_background(
    info: sessions.SessionInfo,
    data: str | Path,
    output: str | Path | None,
    tables: dict[str, str] | None,
    experiment: str | None,
    session_root: str | Path | None,
) -> dict:
    """Start `autofit predict` in a process of its own; return once it runs.

    The use id goes to the process (`AUTOFIT_USE_ID`), so this knows its
    `use.json`. A process that ends before that shows up raises with the end of
    its log, `predict.log` in the session's folder.
    """
    from autofit.session import scoring

    data = _csv_file(data)
    d = Path(info.session_dir)
    use_id = secrets.token_hex(8)
    key = None
    if experiment is not None:
        # Refused here, not in the process: the default file names its folder.
        session = find_session_dir(d / "work")
        if session is None:
            raise ValueError("the session has no experiments yet")
        key = experiment_dir_name(session, experiment, succeeded=True)
    predictions = (
        Path(output).expanduser().resolve()
        if output
        else scoring.default_output(data, key)
    )
    argv = [sys.executable, "-m", "autofit.session.cli", "predict", str(data)]
    argv += ["--session", str(d), "--json", "--output", str(predictions)]
    if key is not None:
        argv += ["--experiment", key]
    for name, path in (tables or {}).items():
        argv += ["--table", f"{name}={Path(path).expanduser().resolve()}"]
    if session_root:
        argv += ["--session-root", str(session_root)]
    log_path = d / "predict.log"
    with open(log_path, "a") as log:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,  # outlives this process and its MCP call
            env={**os.environ, "AUTOFIT_USE_ID": use_id},
        )
    deadline = time.monotonic() + _PREDICT_START_S
    while (sessions.read_use(d) or {}).get("id") != use_id:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace").strip().splitlines()[-5:]
            raise RuntimeError(
                "the prediction ended before it started: " + " | ".join(tail)
            )
        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError(
                f"the prediction did not start in {_PREDICT_START_S:.0f} s; "
                f"see {log_path}"
            )
        time.sleep(0.2)
    text = (
        f"Predicting {data.name} in the background: it is large enough to take "
        "longer than one tool call may. wait_for_session returns when it ends "
        "(woke: predicted); `use` in session_status shows its progress, then the "
        "file and what to know about it (`text`), or the error."
    )
    return {
        "session_id": info.session_id,
        "running": True,
        "use_id": use_id,
        "data": str(data),
        "predictions": str(predictions),
        "text": text,
    }


def score(
    ref: str | None,
    test: str | Path,
    *,
    tables: dict[str, str] | None = None,
    experiments: list[str] | None = None,
    session_root: str | Path | None = None,
) -> dict:
    """The session's metric on a labeled test set the loop never saw.

    The final model and plain TabPFN (the session's baseline, fit on the same
    training rows), and each of `experiments` (numbers, names or folders) by its
    own model (`scoring.experiment_model`), on the same rows. `tables` as for
    `predict`. `text` has them as a table.
    """
    from autofit.session import scoring

    info = sessions.find_session(ref, session_root)
    _refuse_while_predicting(Path(info.session_dir))
    out = _use(
        info,
        "score",
        test,
        lambda: scoring.score_csv(
            info.session_dir, test, tables=tables, experiments=experiments
        ),
        keep=("rows", "metric", "autofit", "tabpfn"),
    )
    return {"session_id": info.session_id, **out, "text": _score_text(out, test)}


def _score_text(out: dict, test: str | Path) -> str:
    """A score's numbers as a table, final model first, plain TabPFN last."""
    direction = "higher" if out.get("greater_is_better", True) else "lower"
    members = out.get("final_model") or []
    numbers = " + ".join(str(m).partition("_")[0] for m in members)
    rows = [(f"final model ({numbers})" if numbers else "final model", out["autofit"])]
    picked = out.get("experiments") or []
    rows += [(p["experiment"], p["score"]) for p in picked]
    rows.append(("plain TabPFN", out["tabpfn"]))
    width = max(len(label) for label, _ in rows)
    lines = [
        f"{Path(test).name}, {_count(out['rows'], 'row')}, {out['metric']} "
        f"({direction} is better)",
        *(f"{label:<{width}}  {_score_cell(value)}" for label, value in rows),
    ]
    lines += _experiment_notes(picked)
    if unlabeled := out.get("unlabeled_rows"):
        lines.append(f"Left out {_count(unlabeled, 'row')} without a target.")
    if out.get("dropped_columns"):
        lines.append(f"Ignored columns the model never saw: {out['dropped_columns']}")
    return "\n".join(lines)


def _score_cell(value: object) -> str:
    if value is None or _nan(value):
        return "-"
    return f"{value:.4f}"


def _experiment_notes(used: list[dict]) -> list[str]:
    """What to know about experiments' models: the ones fit just now."""
    fit_now = [u["experiment"] for u in used if u.get("fit_now")]
    if not fit_now:
        return []
    return [f"Fit on all training rows for this call: {', '.join(fit_now)}."]


def _use(
    info: sessions.SessionInfo,
    kind: str,
    data: str | Path,
    run: Callable[[], dict],
    *,
    keep: tuple[str, ...],
) -> dict:
    """Run a use of the model, kept in `use.json` (with the `keep` keys of its result).

    `predict` and `score` run in the caller's process, so this record is how
    `status` (and the sidebar) learns that the model is in use, and how that ended.
    They run on the TabPFN the session ran on, whatever the setting says now.
    """
    from autofit import settings

    d = info.session_dir
    session_tabpfn = settings.session_endpoint(sessions.read_meta_strict(d))
    given = run

    def run() -> dict:
        with settings.using(session_tabpfn):
            return given()

    # A background prediction's id comes from the process that started it.
    started_by = os.environ.pop("AUTOFIT_USE_ID", None)
    use = {
        "id": started_by or secrets.token_hex(8),
        # `wait` follows a background prediction to its end, and tells it once.
        **({"background": True} if started_by else {}),
        "kind": kind,
        "data": str(Path(data).resolve()),
        "started": time.time(),
        "ended": None,
    }

    def end(**fields: object) -> None:
        # A use that started since is the latest: its record stays.
        sessions.end_use(d, use["id"], ended=time.time(), **fields)

    def progress(done: int, total: int) -> None:
        sessions.end_use(d, use["id"], members_done=done, members_total=total)

    from autofit.core.autofit import PREDICT_PROGRESS

    token = PREDICT_PROGRESS.set(progress)
    with sessions.holding_use_lock(d):
        sessions.write_use(d, use)
        try:
            out = run()
        except BaseException as e:
            end(error=one_line(error_text(e)))
            raise
        finally:
            PREDICT_PROGRESS.reset(token)
        # NaN is no JSON: the sidebar could not read `status` any more.
        end(**{k: None if _nan(out[k]) else out[k] for k in keep})
    return out


def _csv_file(path: str | Path) -> Path:
    """The absolute path of an existing file."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    return resolved


def _nan(value: object) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def check_setup(
    session_root: str | Path | None = None, *, tabpfn_tokens: bool = False
) -> dict:
    """Whether Autofit can run here, and how to fix what is missing.

    The TabPFN token (one call to the TabPFN API), Claude Code (the agent), its
    version and its login, the version of uv (which installs Autofit), and a
    session root it can write to. Each check is `{name, ok, detail, fix}`; `ok` is
    all of them but the `optional` ones: the agents other than the default, shown
    once installed. `agents` says per agent whether it is `ready`, its `models`,
    who pays for its use (`account`) and what an experiment typically costs on
    each model (`usd_range`, when known); with `tabpfn_tokens`, a
    second call to the TabPFN API says what the account has left
    (`tabpfn_tokens_left`).

    A missing or refused token's fix says how to sign in where it runs: `/af login`
    when the plugin started it (`prerequisites.via_plugin`), else `autofit login`
    or `TABPFN_TOKEN` (`_check_tabpfn_token`).
    """
    from autofit.prerequisites import (
        MIN_UV,
        program_version,
        via_plugin,
    )

    checks = []

    def check(
        name: str,
        ok: bool,
        detail: str,
        fix: str | None = None,
        tip: str | None = None,
        cause: str | None = None,
        optional: bool = False,
    ) -> None:
        checks.append(
            {"name": name, "ok": ok, "detail": detail, "fix": None if ok else fix}
            | ({"tip": tip} if tip else {})
            | ({"cause": cause} if cause else {})
            | ({"optional": True} if optional else {})
        )

    from autofit import settings

    try:
        endpoint_set = settings.endpoint() is not None
    except settings.SettingsError:
        endpoint_set = True  # not taken for the API: `tabpfn_endpoint` says why
    asked = None
    if tabpfn_tokens and not endpoint_set:
        from concurrent.futures import ThreadPoolExecutor

        def ask() -> object:
            from autofit.core.usage import tokens_left

            return tokens_left()

        # Its import and its call to the API run while the checks below do.
        pool = ThreadPoolExecutor(1, thread_name_prefix="tabpfn-usage")
        asked = pool.submit(ask)
        pool.shutdown(wait=False)

    plugin = via_plugin()
    on_endpoint = _check_tabpfn_endpoint(check, plugin)
    if not on_endpoint:
        _check_tabpfn_token(check, plugin)

    found = {}
    for agent in agents.AGENTS:
        rows, account = agent.checks()
        required = agent is agents.DEFAULT_AGENT
        installed = rows[0].ok
        # Another agent is optional: shown once installed, never what holds
        # Autofit back.
        if required or installed:
            for row in rows:
                check(row.name, row.ok, row.detail, row.fix, optional=not required)
        ready = all(row.ok for row in rows)
        found[agent.name] = {
            "program": agent.program,
            "models": list(agent.models),
            "ready": ready,
            "account": account,
        }
        # No dollars for a plan: they would be the use at API prices.
        if account != "plan" and agent.usd_per_experiment:
            found[agent.name]["usd_range"] = {
                model: list(low_high)
                for model, low_high in agent.usd_per_experiment.items()
            }
    uv = shutil.which("uv")
    uv_version = program_version(uv) if uv else None
    oldest_uv = ".".join(map(str, MIN_UV))
    # Without uv, or with a version it cannot read, it passes: Autofit runs
    # without uv, and the check is for the known-old ones.
    check(
        "uv",
        uv_version is None or uv_version >= MIN_UV,
        f"uv {'.'.join(map(str, uv_version))}"
        if uv_version
        else ("uv version unknown" if uv else "uv not found (only installs need it)"),
        f"Update uv to {oldest_uv} or newer (`uv self update`, or the way you "
        "installed it) and restart Claude Code: older versions cannot install or "
        "update Autofit.",
    )
    root = Path(session_root or sessions.default_root()).expanduser()
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        writable = os.access(root, os.W_OK)
    except OSError:
        writable = False
    check(
        "session_root",
        writable,
        f"sessions under {root}",
        f"Make {root} writable, or set AUTOFIT_SESSION_ROOT to a folder that is.",
    )
    ok = all(c["ok"] for c in checks if not c.get("optional"))
    missing = [c["fix"] for c in checks if not c["ok"] and not c.get("optional")]
    text = "Autofit is ready." if ok else "Autofit is not ready: " + " ".join(missing)
    out = {
        "ok": ok,
        "checks": checks,
        "text": text,
        "agents": found,
    }
    if asked is not None and not on_endpoint:
        # A refused token's answer says nothing about the account; an endpoint
        # takes no tokens.
        token_ok = any(c["name"] == "tabpfn_token" and c["ok"] for c in checks)
        left = asked.result() if token_ok else None
        out["tabpfn_tokens_left"] = asdict(left) if left else None
    return out


_NOT_CHECKED = "not checked: the TabPFN API could not tell"


def _check_tabpfn_token(check: Callable[..., None], plugin: bool) -> None:
    """The `tabpfn_token` check: `TABPFN_TOKEN` if the API takes it, else the sign-in.

    One request to the API, two with the variable refused. A refused variable
    gives way to a sign-in that is not refused (`prerequisites.token_source`):
    the check passes with a `tip` to remove it. A failed check has a `cause` the
    mod reads (`no_token`, `sign_in_expired`, `variable_refused`): each is fixed
    by a sign-in.
    """
    from autofit.prerequisites import (
        sign_in_verdict,
        token_fix,
        variable_refused_text,
        variable_verdict,
    )

    variable = variable_verdict()
    if variable == "valid":
        check("tabpfn_token", True, "TabPFN API token valid (TABPFN_TOKEN)")
        return
    if variable == "unknown":
        # No answer is no verdict on the token: a fit then says what went wrong.
        check("tabpfn_token", True, f"TabPFN API token set, {_NOT_CHECKED}")
        return
    sign_in = sign_in_verdict()
    if variable == "refused":
        if sign_in in ("valid", "unknown"):
            checked = "" if sign_in == "valid" else f", {_NOT_CHECKED}"
            detail = f"TABPFN_TOKEN refused: Autofit uses your sign-in{checked}"
            tip = variable_refused_text(plugin, sign_in)
            check("tabpfn_token", True, detail, tip=tip)
        else:
            fix = variable_refused_text(plugin, sign_in)
            check(
                "tabpfn_token",
                False,
                "TABPFN_TOKEN refused",
                fix,
                cause="variable_refused",
            )
    elif sign_in == "none":
        fix = token_fix(plugin, expired=False)
        check("tabpfn_token", False, "no TabPFN API token", fix, cause="no_token")
    elif sign_in == "refused":
        fix = token_fix(plugin, expired=True)
        check(
            "tabpfn_token",
            False,
            "TabPFN sign-in expired",
            fix,
            cause="sign_in_expired",
        )
    elif sign_in == "valid":
        check("tabpfn_token", True, "TabPFN API token valid (signed in)")
    else:
        check("tabpfn_token", True, f"TabPFN API token set, {_NOT_CHECKED}")


def _check_tabpfn_endpoint(check: Callable[..., None], plugin: bool = False) -> bool:
    """`check_setup`'s `tabpfn_endpoint` row; whether it replaces the token's.

    Only whether the endpoint answers (`endpoints.reachable`): no prediction,
    which would be billed on every start of Claude Code. A setting that cannot
    be read fails here and is not taken for the API.
    """
    from autofit import settings

    try:
        c = settings.choice()
    except settings.SettingsError as e:
        check(
            "tabpfn_endpoint",
            False,
            f"TabPFN setting not valid: {e}",
            f"Fix it with {settings.HOW_TO_CONFIGURE}.",
        )
        return True
    if c.endpoint is None:
        return False
    from autofit.core.endpoints import reachable

    result = reachable(c.endpoint)
    lead = f"TabPFN: {settings.describe(c)}"
    fix = {
        "key": f"Give the endpoint's key with `autofit configure` or "
        f"{settings.KEY_VARIABLE}"
        + (
            f" (in Claude Code: /af configure key {c.endpoint.platform} "
            f"{c.endpoint.url})."
            if plugin
            else "."
        ),
        "aws": "Sign in to AWS (`aws sso login`, AWS_PROFILE) with access to the "
        "endpoint, or set its profile with `autofit configure`.",
    }.get(
        result.field or "",
        f"Check the endpoint is up and serves TabPFN-4, or change it with "
        f"{settings.HOW_TO_CONFIGURE}.",
    )
    check(
        "tabpfn_endpoint",
        result.ok,
        f"{lead}: {result.detail}",
        fix,
    )
    return True


def quote_tokens(
    data: str | Path,
    *,
    target: str,
    drop_columns: list[str] | None = None,
    cv_folds: int | None = None,
    cv_repeats: int | str | None = None,
    budget: int = 20,
) -> dict:
    """The TabPFN tokens of one experiment on this CSV, on all folds and on one.

    For the scoring question, before the session starts. The data is counted
    and checked as `start` does: rows, and columns without the target, a `fold`
    column and `drop_columns`. A `fold` column's folds, by their own rows,
    replace `cv_folds` (8) and take no `cv_repeats` (a number or "auto").
    `tabpfn` is `usage.fold_quote`'s answer for `budget` experiments, or None
    when the API cannot tell or the user's endpoint is set (no tokens counted).
    Lookup tables are left out: the columns they add take a little more.
    """
    import pandas as pd

    from autofit.core import usage
    from autofit.session.host import check_fold_column, fold_rows, scoring_plan
    from autofit.session.host import drop_columns as checked_drops

    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ControlError(f"budget must be at least 1, not {budget!r}")
    path = _csv_file(data)
    header = [str(c) for c in pd.read_csv(path, nrows=0).columns]
    if target not in header:
        raise ControlError(f"no column {target!r} in {path.name}")
    features = [c for c in header if c != target]
    folds = [c for c in features if c.lower() == "fold"]
    try:
        drops = checked_drops(
            pd.DataFrame(columns=features), drop_columns, target=target
        )
        if folds:
            column = pd.read_csv(path, usecols=[folds[0]])[folds[0]]
            rows, predefined = len(column), fold_rows(column)
        else:
            # The target's labels are short whatever the table holds: read in
            # parts, quoted line breaks counted right.
            chunks = pd.read_csv(path, usecols=[target], chunksize=200_000)
            rows, predefined = sum(len(chunk) for chunk in chunks), None
        if rows == 0:
            raise ValueError(f"{path.name} has no rows")
        held_out = scoring_plan(
            rows,
            fold_rows=predefined,
            fold_column=folds[0] if folds else None,
            n_splits=8 if cv_folds is None else cv_folds,
            n_repeats=cv_repeats,
        )
        if folds:
            check_fold_column(column)
    except ValueError as e:
        raise ControlError(str(e)) from e
    columns = sum(c not in {*folds, *drops} for c in features)
    n_folds = len(predefined) if folds else 8 if cv_folds is None else cv_folds
    repeats = len(held_out) // n_folds
    from autofit import settings

    # On the user's endpoint no TabPFN tokens are counted: the API is not asked.
    on_endpoint = settings.endpoint() is not None
    quote = None if on_endpoint else usage.fold_quote(rows, columns, held_out, budget)
    text = (
        "TabPFN runs on your own endpoint: it counts no TabPFN tokens."
        if on_endpoint
        else _quote_line(quote, n_folds, repeats)
    )
    return {
        "rows": rows,
        "columns": columns,
        "folds": n_folds,
        "fold_column": folds[0] if folds else None,
        "repeats": repeats,
        "budget": budget,
        "tabpfn": quote,
        "text": text,
    }


def _quote_line(quote: dict | None, n_folds: int, repeats: int) -> str:
    """`quote_tokens`' answer in a line: the tokens per experiment, and what fits."""
    if quote is None:
        return "The TabPFN API could not quote this table's tokens."
    every, one = quote["all_folds"], quote["one_fold"]
    several = n_folds * repeats > 1
    scoring = _count(n_folds, "fold") + (f", {repeats} times" if repeats > 1 else "")
    per_all, per_one = every["tokens_per_experiment"], one["tokens_per_experiment"]
    line = f"An experiment takes about {per_all:,} TabPFN tokens"
    line += (
        f" on {scoring}, about {per_one:,} on one" if several else " on its one fold"
    )
    line += "; " + _tokens_left_clause(every) + "."
    fit_all, fit_one = every["experiments_that_fit"], one["experiments_that_fit"]
    if fit_all is None:
        return line
    advised, reset = quote["one_fold_advised"], fit_one == 0
    if reset:
        # Not one experiment runs now: what fits once the limit resets.
        after = every["after_reset"] or 0
        if per_one > after:
            return line + (
                f" One experiment takes more than the {after:,} tokens the account "
                "has once the limit resets."
            )
        line += " The next experiment can run once the limit resets."
        fit_all, fit_one = after // per_all, after // per_one
    fits = _what_fits(every["budget"], fit_all, fit_one, several, advised, reset)
    return line + " " + fits


def _what_fits(
    budget: int, fit_all: int, fit_one: int, several: bool, advised: bool, reset: bool
) -> str:
    """How many of the `budget` experiments fit, on all folds and on one.

    In what is left, or once the limit resets when not one runs before.
    """
    when = "once it resets" if reset else "in what is left"
    if fit_all >= budget:
        on = " on all folds" if several else ""
        return f"A budget of {budget} fits{on}" + (f" {when}." if reset else ".")
    if advised:
        if fit_one >= budget:
            return f"One fold is recommended: a budget of {budget} fits on it {when}."
        line = f"One fold is recommended: about {_count(fit_one, 'experiment')}"
        line += f" {'fits' if fit_one == 1 else 'fit'} on it {when}"
        return line + (f", {fit_all} on all folds." if fit_all else ".")
    if not several:
        verb = "fits" if fit_all == 1 else "fit"
        return f"About {fit_all} of the {budget} experiments {verb} {when}."
    return f"About {fit_all} experiments fit on all folds {when}, {fit_one} on one."


def _tokens_left_clause(fit: dict) -> str:
    """What the TabPFN account has left, from `usage.budget_fit`'s answer."""
    if fit["tokens_left"] is None:
        return "the account has no token limit"
    resets = f", resets {fit['resets']}" if fit.get("resets") else ""
    return (
        f"the account has {fit['tokens_left']:,} left of its {fit['period']} "
        f"limit{resets}"
    )


def list_sessions(
    session_root: str | Path | None = None,
    *,
    data: str | Path | None = None,
    archived: bool = False,
) -> list[dict]:
    """Every session under the root, most recently changed first.

    `data` keeps the sessions on that CSV's table, known by its content
    (`fingerprint.py`): the header is compared first, and the file is read in full
    only when a session has the same columns. Archived sessions are left out unless
    `archived`. Each row says how it was scored (`setup`); rows with the same
    `cv_key` have cross-validated scores that compare.
    """
    listed = sessions.list_sessions(session_root)
    found = [s for s in listed if archived or not s.archived]
    if data is not None:
        columns = fingerprint.csv_columns(data)
        same = [s for s in found if s.dataset and _columns(s) == columns]
        digest = fingerprint.csv_hash(data) if same else None
        found = [s for s in same if digest and s.dataset == digest]
    return [asdict(s) for s in found]


def set_name(
    ref: str | None, text: str, *, session_root: str | Path | None = None
) -> dict:
    """Call a session `text` in lists and the sidebar; an empty text drops the name."""
    info = sessions.find_session(ref, session_root)
    text = " ".join(text.split())[:60]
    sessions.write_label(info.session_dir, name=text or None)
    said = (
        f"named {info.session_id} {text!r}"
        if text
        else f"{info.session_id} has no name"
    )
    return {"session_id": info.session_id, "name": text or None, "text": said}


def archive(
    ref: str | None,
    archived: bool = True,
    *,
    session_root: str | Path | None = None,
) -> dict:
    """Hide a session from the list, or show it again; nothing is deleted."""
    info = sessions.find_session(ref, session_root)
    if archived and info.running:
        raise ControlError(
            f"session {info.session_id} is running: stop it before archiving it"
        )
    sessions.write_label(info.session_dir, archived=archived or None)
    said = (
        f"archived {info.session_id}: hidden from the list, its files kept"
        if archived
        else f"{info.session_id} is back in the list"
    )
    return {"session_id": info.session_id, "archived": archived, "text": said}


# -- helpers --------------------------------------------------------------------


def _columns(info: sessions.SessionInfo) -> list[str] | None:
    dataset = sessions.read_meta(info.session_dir).get("dataset") or {}
    return dataset.get("columns")


def _siblings(
    info: sessions.SessionInfo, session_root: str | Path | None
) -> list[dict]:
    """The other sessions on the same table, newest first, archived ones left out."""
    if not info.dataset:
        return []
    return [
        {
            "session_id": s.session_id,
            "name": s.name,
            "target": s.target,
            "state": s.state,
            "running": s.running,
            "metric": s.metric,
            "best_score": s.best_score,
            "n_experiments": s.n_experiments,
            "compares": bool(s.cv_key) and s.cv_key == info.cv_key,
            "setup": s.setup,
            "created": s.created,
            "updated": s.updated,
        }
        for s in sessions.list_sessions(session_root)
        if s.dataset == info.dataset
        and s.session_id != info.session_id
        and not s.archived
    ]


def _row(row: ExperimentRow) -> dict:
    """An experiment as `status` lists it; every key is always there."""
    return {
        "number": row.number,
        "name": row.name,
        "experiment": Path(row.dir).name if row.dir else None,
        "status": row.status,
        "score": row.score,
        # Before the session's post-processing step; None without one.
        "score_raw": row.score_raw,
        "new_best": row.new_best,
        "beats_baseline": row.beats_baseline,
        "setup": row.setup,
        "requested_by_user": row.name.startswith("user_"),
        "description": row.description or None,
        "error": row.error,
        "runtime_s": round(row.runtime_s, 1) if row.runtime_s is not None else None,
        "ensemble_weight": round(row.ensemble_weight, 4)
        if row.ensemble_weight is not None
        else None,
    }


# Experiment fields `trim_status` leaves out at these values: they say nothing,
# and the tools' descriptions name them. The sidebar reads every key from
# `autofit status --json`, which keeps them.
_ROW_DEFAULTS = {
    "new_best": False,
    "setup": False,
    "requested_by_user": False,
    "error": None,
    "ensemble_weight": None,
}
# What `status` says that stays the same while a session runs. `wait` leaves it
# out: the caller has it from `status` and would read it again on every return.
_FIXED = ("session_dir", "data", "dataset", "setup", "created")


def trim_status(out: dict, *, fixed: bool = True) -> dict:
    """`status`, `wait`, `results` or `recap` as the MCP tools return it.

    Nothing that carries information is left out.
    Experiment rows drop the fields at their `_ROW_DEFAULTS`; `recent` goes when
    `experiments` lists every experiment, as it repeats the last of them; without
    `fixed`, the `_FIXED` fields go too.
    """

    def row(r: dict) -> dict:
        return {
            k: v
            for k, v in r.items()
            if k not in _ROW_DEFAULTS or v != _ROW_DEFAULTS[k]
        }

    view = {k: v for k, v in out.items() if fixed or k not in _FIXED}
    if "experiments" in view:
        view.pop("recent", None)
    for key in ("recent", "experiments", "since"):
        if key in view:
            view[key] = [row(r) for r in view[key]]
    if isinstance(view.get("best"), dict) and "status" in view["best"]:
        view["best"] = row(view["best"])
    return view


def compact_json(out: object) -> str:
    """`out` as JSON without indentation, as the MCP tools return it."""
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False, default=str)


def diff(
    ref: str | None,
    experiment: str | int,
    *,
    session_root: str | Path | None = None,
) -> dict:
    """What an experiment's `train.py` changes (see `changes`), by number or name.

    The baseline has no script of its own: `train_py` and `changes` are None.
    """
    info = sessions.find_session(ref, session_root)
    work = Path(info.session_dir) / "work"
    session = find_session_dir(work) if work.exists() else None
    if session is None:
        raise ControlError(f"session {info.session_id} has no experiments yet")
    text = str(experiment).strip()
    matches = []
    for d in sorted(p for p in session.iterdir() if p.is_dir()):
        number, _, rest = d.name.partition("_")
        if text in (d.name, rest) or (
            text.isdigit() and number.isdigit() and int(text) == int(number)
        ):
            matches.append(d)
    if not matches:
        raise ControlError(f"no experiment {text!r} in session {info.session_id}")
    # A name can belong to a failed attempt and a later one; the later wins.
    found = matches[-1]
    script = found / "train.py"
    return {
        "session_id": info.session_id,
        "state": info.state,
        "experiment": found.name,
        "train_py": str(script.resolve())
        if script.is_file() and _inside(script, work)
        else None,
        "changes": changes(script, root=work),
    }


def changes(
    train_py: str | Path | None,
    *,
    cache_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict | None:
    """What an experiment's `train.py` changes, as a unified diff.

    The agent writes every `train.py` whole and names the script it started
    from in `based_on=`: the diff is against that one when it is an earlier
    experiment that ran (it has a record) or the working dir's template
    (`baseline`), else against the one of those it differs from least. The
    arguments of `evaluate()` every experiment sets anew are left out. At most
    `_CHANGE_LINES` lines: a hunk that does not fit is cut, with a header that
    counts the lines shown; `more` says whether lines were left out. None when
    there is no script. With `cache_dir`, the result is kept there per script
    and reused while neither the script nor the log of experiments changes.

    The agent writes the experiment dirs and the pending entries, so only a
    `train.py` inside `root` (the session's work dir; by default the one the
    path names) is read, never through a symlink: status output reaches the
    user and Claude, and must not carry other files.
    """
    if not train_py:
        return None
    path = Path(train_py)
    work = Path(root) if root is not None else path.parents[2]
    if not _inside(path, work):
        return None
    experiments = path.parents[1]
    log = experiments / "experiments.jsonl"
    try:
        logged = log.stat().st_mtime_ns if log.exists() else 0
        key = f"{path.stat().st_mtime_ns}:{logged}"
    except OSError:
        return None
    cached = Path(cache_dir) / f"{path.parent.name}.json" if cache_dir else None
    if cached is not None:
        try:
            stored = json.loads(cached.read_text())
            if stored.get("key") == key:
                return stored["changes"]
        except (OSError, json.JSONDecodeError, AttributeError, KeyError):
            pass
    out = _changes(path, experiments, work)
    if cached is not None:
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            steering.write_json(cached, {"key": key, "changes": out})
        except OSError:
            pass
    return out


def _changes(path: Path, experiments: Path, work: Path) -> dict | None:
    try:
        new = _script_lines(path, work)
    except (OSError, UnicodeDecodeError):
        return None
    ran = {Path(r["dir"]).name for r in read_records(experiments)}
    candidates = [
        (candidate, label)
        for candidate, label in diffs.earlier_scripts(
            experiments, diffs.experiment_number(path.parent.name), ran
        )
        if _inside(candidate, work)
    ]
    found = diffs.base_hunks(new, candidates, path.parent.name, diffs.based_on(path))
    if found is None:
        return None
    label, hunks = found
    shown: list[str] = []
    for hunk in hunks:
        room = _CHANGE_LINES - len(shown)
        if len(hunk) <= room:
            shown += hunk
            continue
        if room > 1:
            shown += _cut_hunk(hunk, room)
        break
    return {
        "against": label,
        "diff": "\n".join(shown),
        "more": len(shown) < sum(len(h) for h in hunks),
    }


def _cut_hunk(hunk: list[str], size: int) -> list[str]:
    """The start of a hunk, `size` lines with its header recounted for them."""
    body = hunk[1:size]
    match = _HUNK.match(hunk[0])
    if match is None:
        return hunk[:size]
    old = sum(1 for line in body if not line.startswith("+"))
    new = sum(1 for line in body if not line.startswith("-"))
    header = f"@@ -{match.group(1)},{old} +{match.group(2)},{new} @@"
    return [header, *body]


def _inside(path: Path, work: Path) -> bool:
    """Whether `path` is a `train.py` in `work`, reached without a symlink."""
    return path.name == "train.py" and diffs.inside(path, work)


def _script_lines(path: Path, work: Path) -> list[str]:
    if not _inside(path, work):
        raise OSError(f"{path} is not a script in {work}")
    return diffs.script_lines(path)


def _count(n: object, noun: str) -> str:
    """`1 experiment`, `3 experiments`."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


_ENDED = {
    "budget": "the budget is used up",
    "stop": "you stopped it",
    "cost_limit": "the LLM cost limit was reached",
    "turn_limit": "the agent reached its turn limit",
    "agent_finished": "the agent finished",
}


def _setup(meta: dict, progress: AutofitProgress) -> dict:
    """How the session was set up: task, metric, cross-validation, data, agent.

    The cross-validation comes from the session's `_cv_config.json` once the
    baseline ran (Autofit's defaults before that); predefined folds in the data
    replace it. Every key is always there.
    """
    config = dict(meta.get("config") or {})
    profile = dict(meta.get("profile") or {})
    cv = {
        "n_splits": config.get("n_splits", 8),
        "n_repeats": config.get("n_repeats", 1),
        "single_fold": bool(config.get("single_fold")),
    }
    if progress.session_dir:
        try:
            cv |= json.loads(
                (Path(progress.session_dir) / "_cv_config.json").read_text()
            )
        except (OSError, json.JSONDecodeError):
            pass
    task = config.get("task")
    single = bool(cv.get("single_fold"))
    if profile.get("fold_column"):
        kind = "predefined"
    elif single:
        kind = "single split"
    else:
        kind = "stratified k-fold" if task == "classification" else "k-fold"
    # `auto` repeats come to a count set by the rows; predefined folds and a
    # single fold run once.
    auto = cv.get("n_repeats") == "auto"
    repeats = profile.get("n_repeats") if auto else cv.get("n_repeats")
    if kind == "predefined" or single:
        repeats, auto = 1, False
    data = (meta.get("data") or {}).get("csv")
    tables = (meta.get("data") or {}).get("tables") or {}
    table_rows = profile.get("tables") or {}
    # The column each table joins to the rows on; None: reference rows used whole.
    keys = (meta.get("data") or {}).get("table_keys") or {}
    return {
        "data": Path(data).name if data else None,
        "tables": {
            name: {
                "file": Path(path).name,
                "rows": table_rows.get(name),
                "key": keys.get(name),
            }
            for name, path in tables.items()
        },
        "target": (meta.get("data") or {}).get("target"),
        "dropped_columns": (meta.get("data") or {}).get("drop") or [],
        "task": task,
        "metric": progress.metric,
        "greater_is_better": progress.greater_is_better,
        # What a custom metric measures, in its own words; None for a built-in.
        "metric_description": (meta.get("custom_metric") or {}).get("description"),
        # What the step fit on out-of-fold predictions before the metric scores
        # them does, in words; None without one.
        "postprocess": _postprocess_text(config, meta),
        "cv": {
            "kind": kind,
            "n_splits": profile.get("folds") or cv.get("n_splits"),
            "n_repeats": repeats,
            "repeats_auto": auto,
            "single_fold": single,
            "fold_column": profile.get("fold_column"),
        },
        "rows": profile.get("rows"),
        "features": profile.get("features"),
        "kinds": profile.get("kinds"),
        "missing_share": profile.get("missing_share"),
        "classes": profile.get("classes"),
        "smallest_class_share": profile.get("smallest_class_share"),
        # The class two-class metrics score as "yes" (average precision).
        "positive_class": profile.get("positive_class"),
        "target_range": profile.get("target_range"),
        "model": config.get("model"),
        "effort": config.get("effort"),
        "portfolio": config.get("use_portfolio", True) is not False,
        # The fixed test set the steps may learn from (`unlabeled_rows`), or None.
        "test_set": (meta.get("data") or {}).get("test_set"),
        "max_cost_usd": meta.get("max_cost_usd"),
        "context": meta.get("context") or None,
    }


def _postprocess_text(config: dict, meta: dict) -> str | None:
    """What a session's post-processing step does, in words; None without one."""
    own = bool((meta.get("custom_metric") or {}).get("postprocess"))
    if not (config.get("postprocess") or own):
        return None  # without loading numpy for `autofit status`
    from autofit.core.postprocess import describe

    return describe(config.get("postprocess"), own)


def _next_step(s: dict) -> str:
    """What the user can do now, true to the phase the session is in."""
    if s["pending"]:
        return "An experiment waits for your decision: approve, edit or skip it."
    if s["state"] == "fitting":
        if s["phase"] in ("retrain", "done"):
            return (
                "Building the final model; steering now becomes notes for `continue`."
            )
        if s["stopping"] and s["phase"] == "setup" and not s["experiments_done"]:
            return "Stopping once the baseline is scored; the fit then ends with it."
        if s["stopping"]:
            return "Stopping: the fit builds the final model from the best so far."
        if s["control"].get("paused"):
            if s["control"].get("question") and s["control"].get("question_paused"):
                return (
                    "Paused: the agent asks you something (`control.question`). "
                    "Your answer, sent to the agent, resumes the session; or "
                    "resume it without one, or stop it."
                )
            if s["control"].get("question"):
                return (
                    "Paused, and the agent asks you something (`control.question`). "
                    "Your answer reaches the agent, but the session was paused "
                    "before it asked and stays paused until it is resumed."
                )
            if s["control"].get("limit"):
                reason = str(s["control"]["limit"].get("reason") or "").rstrip(".")
                if s["control"]["limit"].get("kind") == "endpoint":
                    return (
                        f"Paused: your TabPFN endpoint failed experiment after "
                        f"experiment: {reason}. Fix it (`autofit doctor` checks it), "
                        "then resume; or stop to finish with the best model so far."
                    )
                return (
                    f"Paused at a limit: {reason}. Nothing runs or is spent while "
                    "paused. Resume once the limit has reset, or stop to finish "
                    "with the best model so far."
                )
            if s["control"].get("data_issue"):
                return (
                    f"Paused: the agent flagged a data issue in "
                    f"{s['control']['data_issue']} (its description says what), "
                    "so the scores so far are too good. Start a new session on "
                    "data without the issue, or resume this one as it is."
                )
            if s["phase"] == "agent" and s["budget"]["left"] == 0:
                return "Paused: resume to let the fit build the final model."
            return "Paused: resume to let the next experiment run."
        if s["phase"] == "agent" and s["budget"]["left"] == 0:
            return (
                "The budget is used up: the agent finishes, then the fit builds "
                "the final model."
            )
        if s["phase"] == "setup":
            return (
                "Setting up: the baseline runs first; the agent reads what you "
                "steer once it starts."
            )
        if s["control"].get("approval"):
            return (
                "Approval on: the agent is writing its next experiment; it waits "
                "here for your decision once ready (wait returns then)."
            )
        return "Fitting: wait, steer the agent with what you know, or stop it."
    if s["state"] == "fitted":
        if s["continue"]["mode"] == "rebuild" and s["stop_reason"] != "error":
            why = _ENDED.get(s["stop_reason"] or "", "")
            return (
                f"Done{': ' + why if why else ''}. The ensemble choices changed "
                "since the final model was built: `continue` builds it again with "
                "them, with no new experiment."
            )
        if s["stop_reason"] in LIMIT_STOPS:
            cause = (s["last_error"] or "the agent's usage limit was reached").rstrip(
                "."
            )
            left = s["budget"]["left"]
            more = (
                f"`continue` runs the {_count(left, 'experiment')} left of the budget"
                if left
                else "`continue` runs more experiments"
            )
            return (
                f"Ended early: {cause}. The final model is built from the best so "
                f"far. Once the limit resets, {more}."
            )
        if s["stop_reason"] == "error":
            cause = (s["last_error"] or "see host.log").rstrip(".")
            if s["resumable"]:
                left = _count(s["budget"]["left"], "experiment")
                return (
                    f"Ended on an error: {cause}. The model is from before it. "
                    f"`continue` resumes the {left} left of the budget."
                )
            return (
                f"Done, with an error: {cause}. The final model of this round was "
                "not built. `continue` builds it again from the experiments "
                "already scored, with no new one."
            )
        why = _ENDED.get(s["stop_reason"] or "", "")
        return (
            f"Done{': ' + why if why else ''}. Read the results; continue with "
            "more experiments if needed."
        )
    if s["state"] == "interrupted":
        left = s["budget"]["left"]
        resume = (
            f"resumes with the {_count(left, 'experiment')} left and builds it"
            if left
            else "builds it from the experiments already scored, with no new one"
        )
        return (
            "Interrupted: the session host stopped before the fit finished, so "
            f"there is no final model. `continue` {resume}."
        )
    if s["state"] == "failed":
        cause = (s["last_error"] or "see host.log").rstrip(".")
        return (
            f"Failed: {cause}. There is nothing to continue from: fix the cause "
            "(the TabPFN token or the data, see host.log) and start a new session."
        )
    return "Nothing runs."


def _existing(path: Path) -> str | None:
    return str(path) if path.exists() else None


def _report_path(session_dir: Path, meta: dict) -> str | None:
    """The report in the user's folder, else the session folder's own copy.

    The fit writes both when it ends: an HTML page since the report became a
    page, a Markdown file before. The one in the user's
    folder can be moved or deleted, and older sessions have only theirs.
    """
    if meta.get("report"):
        saved = Path(meta["report"])
        for path in (saved.with_suffix(".html"), saved):
            if found := _existing(path):
                return found
    for name in ("report.html", "report.md"):
        reports = sorted((session_dir / "work").glob(f"experiments*/{name}"))
        if reports:
            return str(reports[-1])
    return None


def _final_model(session_dir: Path) -> dict | None:
    """What the fit built: `ensemble` (with its weights) or one `experiment`.

    From `final_model.json`, so it names the model saved, whatever the controls
    say now; None before a final model is built.
    """
    found = sorted((session_dir / "work").glob(f"experiments*/{FINAL_MODEL_FILE}"))
    built = read_json(found[-1]) if found else {}
    if not built:
        return None
    weights = built.get("weights")
    return {
        "kind": "ensemble" if weights else "experiment",
        "best": built.get("best"),
        "weights": weights or None,
    }


def _final_postprocess(session_dir: Path) -> dict | None:
    """The final model's post-processing step and what it was fit to; None without.

    From `final_model.json`, written when the fit builds the final model.
    """
    found = sorted((session_dir / "work").glob("experiments*/final_model.json"))
    if not found:
        return None
    try:
        step = json.loads(found[-1].read_text()).get("postprocess")
    except (OSError, json.JSONDecodeError):
        return None
    if not step:
        return None
    from autofit.core.postprocess import fitted_text

    return {
        "step": step.get("name"),
        "fitted": step.get("state"),
        "text": fitted_text(step.get("name"), step.get("state")),
    }


def _facts_path(session_dir: Path) -> str | None:
    """The report's facts (`report_facts.json`): every number on the page."""
    found = sorted((session_dir / "work").glob("experiments*/report_facts.json"))
    return str(found[-1]) if found else None


def _test_set(meta: dict) -> str | None:
    """The session's fixed test set (`test_set`), its path; None without one."""
    return (meta.get("data") or {}).get("test_set")
