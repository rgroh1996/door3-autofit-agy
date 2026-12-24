"""Sessions on disk: what `autofit sessions` lists and `autofit status` finds.

Every session directory, named by its id, holds `session.json`, which its host
keeps current: where the data came from, the lifecycle state, the best experiment,
the round, LLM spend, notes for the next round, which table it ran on and how it
is scored, and the pid and socket of the running host. `label.json` holds what the
user set: a name, and whether the session is archived (hidden from the list).
`use.json` holds the latest `predict` or `score` with the model, written by the
process that runs it. The host writes neither file. The model and the experiments
are files next to them; a stopped session is restored from these files.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from autofit.steering import pid_alive, write_json

DEFAULT_ROOT = Path("~/.autofit/sessions")
ROOT_ENV = "AUTOFIT_SESSION_ROOT"
META = "session.json"
HOST_LOCK = "host.lock"  # held by the session's host for as long as it lives
LABEL = "label.json"
USE = "use.json"
USE_LOCK = "use.lock"  # held, shared, by each process that uses the model
USE_RECORD_LOCK = "use.json.lock"  # held while `use.json` is written
MODEL_VERSIONS = "model_versions.json"
# The main table's key when a session has lookup tables: `train.pkl` holds
# `{MAIN_TABLE: X, **tables}`, the input `Autofit` fits and predicts on.
MAIN_TABLE = "train"
# What `model.pkl` needs to load as it was saved: the pickle format and the code
# of the classes it holds. By distribution name, as `importlib.metadata` has it.
_MODEL_PACKAGES = (
    "autofit",
    "cloudpickle",
    "scikit-learn",
    "pandas",
    "numpy",
    "tabpfn-client",
)

# States in which the host is working; a session left in one by a host that is no
# longer running is shown as what its files allow (`disk_state`).
BUSY = ("fitting",)


@dataclass
class SessionInfo:
    """One session as `autofit sessions` lists it."""

    session_id: str
    session_dir: str
    data: str | None  # the data CSV
    target: str | None
    state: str  # the running host's lifecycle state, else `disk_state`
    running: bool  # a host is running and listening on `socket`
    socket: str | None
    metric: str | None
    best_name: str | None
    best_score: float | None
    n_experiments: int
    round: int
    updated: float  # unix time of the last change
    created: float | None = None  # unix time the session started
    dataset: str | None = None  # the table's content hash (`fingerprint.py`)
    dataset_name: str | None = None  # the data file's name
    cv_key: str | None = None  # same key: the cross-validated scores compare
    name: str | None = None  # what the user called it
    audience: str | None = None  # how much ML the user knows (beginner..expert)
    archived: bool = False  # hidden from the list
    setup: str = ""  # how it is scored, in a few words (`setup_line`)


def read_meta(session_dir: str | Path) -> dict:
    """`session.json` of a session ({} if missing or unreadable).

    Where the session runs must not be taken from this: use `read_meta_strict`.
    """
    try:
        return read_meta_strict(session_dir)
    except ValueError:  # SettingsError
        return {}


def read_meta_strict(session_dir: str | Path) -> dict:
    """`session.json` of a session; {} if there is none yet.

    Raises:
        SettingsError: If it is there but cannot be read as a JSON object, so
            where the session's TabPFN runs is not known (and must not be taken
            for the API, `autofit.settings.session_endpoint`).
    """
    from autofit.settings import SettingsError

    path = Path(session_dir) / META
    try:
        meta = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        meta = None
    if not isinstance(meta, dict):
        raise SettingsError(
            f"{path} cannot be read, so where the session's TabPFN runs is not known"
        )
    return meta


def write_meta(session_dir: str | Path, meta: dict) -> None:
    """Replace `session.json` atomically."""
    write_json(Path(session_dir) / META, meta)


def read_label(session_dir: str | Path) -> dict:
    """`label.json` of a session ({} if missing or unreadable)."""
    try:
        label = json.loads((Path(session_dir) / LABEL).read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return label if isinstance(label, dict) else {}


def write_label(session_dir: str | Path, **changes: object) -> dict:
    """Update `label.json` atomically; a None value drops the key."""
    label = read_label(session_dir) | changes
    label = {k: v for k, v in label.items() if v is not None}
    write_json(Path(session_dir) / LABEL, label)
    return label


@contextmanager
def _use_record_lock(session_dir: Path) -> Iterator[None]:
    """Held while `use.json` is written, so a check and its write are one step."""
    with open(session_dir / USE_RECORD_LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _use_record(session_dir: Path) -> dict:
    try:
        return json.loads((session_dir / USE).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def write_use(session_dir: str | Path, use: dict) -> None:
    """Replace `use.json` atomically: a use starts."""
    d = Path(session_dir)
    with _use_record_lock(d):
        write_json(d / USE, use)


def end_use(session_dir: str | Path, use_id: str, **fields: object) -> None:
    """Add `fields` to the use `use_id`, unless a later use has replaced it."""
    d = Path(session_dir)
    with _use_record_lock(d):
        use = _use_record(d)
        if use.get("id") == use_id:
            write_json(d / USE, use | fields)


@contextmanager
def holding_use_lock(session_dir: str | Path) -> Iterator[None]:
    """Hold the use lock while the model is in use; shared, as uses may overlap."""
    with open(Path(session_dir) / USE_LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        yield


def _use_lock_held(session_dir: Path) -> bool:
    """Whether a live process uses the model: a lock dies with its process."""
    try:
        with open(session_dir / USE_LOCK) as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def read_use(session_dir: str | Path) -> dict | None:
    """The latest `predict` or `score` with the current model, and whether it runs.

    A use that ended without a word (its process is gone) has an `error`. One
    that started before the model was saved again used an older model: None,
    unless it still runs (a background prediction outlives a rebuild, and a
    second one must still be refused and the first one's end reported).
    """
    d = Path(session_dir)
    use = _use_record(d)
    try:
        model_saved = (d / "model.pkl").stat().st_mtime
    except OSError:
        return None
    if not isinstance(use, dict):
        return None
    running = use.get("ended") is None and _use_lock_held(d)
    if float(use.get("started") or 0) < model_saved and not running:
        return None
    use["running"] = running
    if use.get("ended") is None and not use["running"]:
        use["error"] = "it stopped before it finished"
    return use


def has_experiments(session_dir: str | Path) -> bool:
    """Whether Autofit logged any experiment in the session's work dir."""
    work = Path(session_dir) / "work"
    return any((d / "experiments.jsonl").exists() for d in work.glob("experiments*"))


def disk_state(session_dir: str | Path) -> str:
    """The resting state a session's files allow.

    fitted with a saved model; interrupted when a fit logged experiments but saved
    no model; failed when a fit stopped before any experiment; idle otherwise.
    """
    d = Path(session_dir)
    if (d / "model.pkl").exists():
        return "fitted"
    if (d / "train.pkl").exists():
        return "interrupted" if has_experiments(d) else "failed"
    return "idle"


def host_holds_lock(session_dir: str | Path) -> bool:
    """Whether a host holds the session's lock, so one is alive.

    A host that died without cleaning up (killed, a reboot) leaves its socket
    file and its pid in `session.json`, and the pid can since belong to another
    process; its lock is gone with it. The check takes a shared lock for an
    instant, so two checks never see each other as a host.
    """
    try:
        with open(Path(session_dir) / HOST_LOCK) as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def info(session_dir: str | Path) -> SessionInfo:
    """What a session directory says about its session."""
    d = Path(session_dir).resolve()
    meta = read_meta(d)
    socket = meta.get("socket")
    running = (
        bool(socket)
        and pid_alive(meta.get("pid"))
        and Path(socket).exists()
        and host_holds_lock(d)
    )
    state = meta.get("state") or "idle"
    if not meta or (not running and state in BUSY):
        state = disk_state(d)
    data = meta.get("data") or {}
    best = meta.get("best") or {}
    dataset = meta.get("dataset") or {}
    label = read_label(d)
    try:
        updated = float(meta.get("updated") or (d / META).stat().st_mtime)
    except OSError:
        updated = d.stat().st_mtime
    return SessionInfo(
        session_id=str(meta.get("session_id") or d.name),
        session_dir=str(d),
        data=data.get("csv"),
        target=meta.get("target") or data.get("target"),
        state=state,
        running=running,
        socket=socket if running else None,
        metric=meta.get("metric"),
        best_name=best.get("name"),
        best_score=best.get("score"),
        n_experiments=int(meta.get("n_experiments") or 0),
        round=int(meta.get("round") or 1),
        updated=updated,
        created=float(meta["created"]) if meta.get("created") else None,
        dataset=dataset.get("hash"),
        dataset_name=dataset.get("name"),
        cv_key=meta.get("cv_key"),
        name=label.get("name"),
        audience=meta.get("audience"),
        archived=bool(label.get("archived")),
        setup=setup_line(meta),
    )


def setup_line(meta: dict) -> str:
    """How a session is scored, in a few words: `roc_auc · 8 predefined folds`.

    A post-processing step follows the metric: `qwk with cut_points · 8 folds`, or
    `call_cost with its own post-processing` for a metric file's own.
    """
    config = meta.get("config") or {}
    profile = meta.get("profile") or {}
    folds = profile.get("folds")
    if profile.get("fold_column"):
        cv = (
            f"first of {folds} predefined folds"
            if config.get("single_fold")
            else f"{folds} predefined folds"
        )
    elif config.get("single_fold"):
        cv = "single split"
    else:
        repeats = config.get("n_repeats") or 1
        cv = f"{config.get('n_splits') or 8} folds" + (
            f" x{repeats}" if repeats != 1 else ""
        )
    drop = (meta.get("data") or {}).get("drop")
    without = f" · without {', '.join(drop)}" if drop else ""
    tables = (meta.get("data") or {}).get("tables")
    joined = f" · with {', '.join(tables)}" if tables else ""
    own = (meta.get("custom_metric") or {}).get("postprocess")
    step = config.get("postprocess") or ("its own post-processing" if own else None)
    metric = (meta.get("metric") or "default metric") + (
        f" with {step}" if step else ""
    )
    return f"{metric} · {cv}{without}{joined}"


def default_root() -> Path:
    """Where sessions live when no root is given.

    `$AUTOFIT_SESSION_ROOT` when set, else `~/.autofit/sessions`.
    """
    return Path(os.environ.get(ROOT_ENV) or DEFAULT_ROOT).expanduser()


def list_sessions(root: str | Path | None = None) -> list[SessionInfo]:
    """Every session under `root`, most recently changed first."""
    base = Path(root or default_root()).expanduser()
    if not base.is_dir():
        return []
    dirs = [d for d in base.iterdir() if (d / META).is_file()]
    return sorted((info(d) for d in dirs), key=lambda s: s.updated, reverse=True)


def find_session(ref: str | Path | None, root: str | Path | None = None) -> SessionInfo:
    """A session by directory, id (or id prefix), or the most recent one.

    Only a session of this user under `root` is found: a session's commands load
    its pickled data and model, so a directory planted elsewhere, or by another
    user, must not be opened by naming it.
    """
    base = Path(root or default_root()).expanduser().resolve()
    if ref is not None and (Path(ref).expanduser() / META).is_file():
        d = Path(ref).expanduser().resolve()
        if base not in d.parents:
            raise LookupError(f"{d} is not a session under {base} (see --session-root)")
        return _own(info(d))
    if ref is None:
        sessions = list_sessions(root)
        # Not a session whose start failed: idle, with no data.
        started = [s for s in sessions if s.data or s.running or s.state != "idle"]
        if not started:
            raise LookupError(f"no sessions under {base}")
        return _own(started[0])
    # A session's directory is named by its id: only the match is read.
    matches = [
        d
        for d in (base.iterdir() if base.is_dir() else ())
        if d.name.startswith(str(ref)) and (d / META).is_file()
    ]
    if len(matches) != 1:
        found = "no session" if not matches else f"{len(matches)} sessions"
        raise LookupError(f"{found} matching {ref!r} under {base}")
    return _own(info(matches[0]))


def find_target(ref: str | Path | None, root: str | Path | None = None) -> SessionInfo:
    """The session a command changes: as `find_session`, but never a guess.

    With no `ref` the most recent session is the one running session if there is
    one. With several running, "the most recent" changes from moment to moment
    (every host keeps its `session.json` current), so the command is refused and
    the sessions are named.
    """
    if ref is None:
        running = [s for s in list_sessions(root) if s.running]
        if len(running) > 1:
            names = ", ".join(
                f"{s.session_id} ({s.name or s.data or 'unnamed'})" for s in running
            )
            raise LookupError(
                f"{len(running)} sessions are running: say which one ({names})"
            )
        if running:
            return _own(running[0])
    return find_session(ref, root)


def _own(session: SessionInfo) -> SessionInfo:
    """The session, if this user owns its directory."""
    if Path(session.session_dir).stat().st_uid != os.getuid():
        raise LookupError(f"session {session.session_id} belongs to another user")
    return session


def model_versions() -> dict[str, str]:
    """Python and the packages `model.pkl` depends on, as installed here."""
    found = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    for name in _MODEL_PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "not installed"
    # `check_model_versions` compares only this hash, not the release.
    found["autofit"] += f"+{_source_hash()}"
    return found


def _source_hash() -> str:
    """A short hash of Autofit's `core` package, as installed here.

    `core` holds the classes a model's pickle refers to; the session layer, the
    CLI and the MCP server can change without a saved model loading differently.
    """
    package = Path(__file__).resolve().parents[1] / "core"
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def write_model_versions(session_dir: str | Path) -> None:
    """Record what the session's `model.pkl` was saved with, next to it."""
    write_json(Path(session_dir) / MODEL_VERSIONS, model_versions())


def check_model_versions(session_dir: str | Path) -> None:
    """Refuse a `model.pkl` saved with other versions than the ones here.

    A pickle holds classes by reference and the agent's code by value: under
    another Python or other packages it may not load, or load and predict
    differently. A model saved before versions were recorded is not checked.
    Autofit counts by the hash of its `core` alone, not its release: a release
    that leaves `core` as it was loads the models of the ones before.
    """
    try:
        saved = json.loads((Path(session_dir) / MODEL_VERSIONS).read_text())
    except (OSError, json.JSONDecodeError):
        return
    here = model_versions()

    def compared(name: str, version: str | None) -> str | None:
        if name == "autofit" and version is not None:
            return version.rpartition("+")[2]
        return version

    differ = [
        name
        for name in saved
        if compared(name, saved[name]) != compared(name, here.get(name))
    ]
    if not differ:
        return
    then = ", ".join(f"{n} {saved[n]}" for n in differ)
    now = ", ".join(f"{n} {here.get(n, 'not installed')}" for n in differ)
    raise ValueError(
        f"session {Path(session_dir).name}'s model was saved with {then}; this is "
        f"{now}. A saved model loads only with the versions that saved it: use "
        f"those, or start a new session on the same data."
    )
