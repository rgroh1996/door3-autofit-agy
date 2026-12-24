"""Sessions on disk: state from files, listing, lookup by id."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from session_helpers import hold_host_lock

from autofit.session import sessions


def _session(
    root: Path, sid: str, *, files: tuple[str, ...] = (), **meta: object
) -> Path:
    d = root / sid
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text("")
    for name in files:
        path = d / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    if meta:
        sessions.write_meta(d, {"session_id": sid, **meta})
    return d


@pytest.mark.parametrize(
    ("files", "state"),
    [
        ((), "idle"),
        (("train.pkl",), "failed"),
        (("train.pkl", "work/experiments_a/experiments.jsonl"), "interrupted"),
        (("train.pkl", "model.pkl"), "fitted"),
    ],
)
def test__disk_state__files__resting_state(
    tmp_path: Path, files: tuple[str, ...], state: str
) -> None:
    d = _session(tmp_path, "s", files=files)

    assert sessions.disk_state(d) == state


def test__info__busy_state_without_a_host__state_from_the_files(
    tmp_path: Path,
) -> None:
    d = _session(
        tmp_path,
        "s",
        files=("model.pkl",),
        state="fitting",
        pid=None,
        data={"csv": "/d/churn.csv", "target": "churn"},
        best={"name": "007_ratios", "score": 0.81},
        metric="roc_auc",
        n_experiments=9,
        round=2,
    )

    info = sessions.info(d)

    assert info.state == "fitted" and not info.running and info.socket is None
    assert info.data == "/d/churn.csv" and info.target == "churn"
    assert (info.best_name, info.best_score, info.round) == ("007_ratios", 0.81, 2)


def test__info__live_pid_and_socket__running_with_the_hosts_state(
    tmp_path: Path,
) -> None:
    sock = tmp_path / "s.sock"
    sock.write_text("")
    d = _session(tmp_path, "s", state="fitting", pid=os.getpid(), socket=str(sock))
    hold_host_lock(d)

    info = sessions.info(d)

    assert info.running and info.state == "fitting" and info.socket == str(sock)


def test__info__live_pid_and_socket_of_a_dead_host__not_running_state_from_disk(
    tmp_path: Path,
) -> None:
    # The host was killed: its socket file stays, and its pid is another process's.
    sock = tmp_path / "s.sock"
    sock.write_text("")
    d = _session(
        tmp_path,
        "s",
        files=("train.pkl", "work/experiments_a/experiments.jsonl", "host.lock"),
        state="fitting",
        pid=os.getpid(),
        socket=str(sock),
    )

    info = sessions.info(d)

    assert not info.running and info.socket is None
    assert info.state == "interrupted"


def test__find_session__by_dir_prefix_or_latest(tmp_path: Path) -> None:
    _session(tmp_path, "aa11", state="fitted", updated=100.0)
    newer = _session(tmp_path, "ab22", state="fitted", updated=200.0)

    assert sessions.find_session(None, tmp_path).session_id == "ab22"
    assert sessions.find_session("aa", tmp_path).session_id == "aa11"
    assert sessions.find_session(newer, tmp_path).session_dir == str(newer.resolve())
    with pytest.raises(LookupError, match="2 sessions matching 'a'"):
        sessions.find_session("a", tmp_path)
    with pytest.raises(LookupError, match="no session matching 'zz'"):
        sessions.find_session("zz", tmp_path)


def test__find_session__root_from_the_environment__its_sessions_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(tmp_path / "elsewhere", "aa11", state="fitted", updated=100.0)
    monkeypatch.setenv(sessions.ROOT_ENV, str(tmp_path / "elsewhere"))

    assert sessions.default_root() == tmp_path / "elsewhere"
    assert sessions.find_session(None).session_id == "aa11"


def test__find_session__directory_outside_the_root__refused(tmp_path: Path) -> None:
    outside = _session(tmp_path / "elsewhere", "cc33", state="fitted")

    with pytest.raises(LookupError, match="is not a session under"):
        sessions.find_session(outside, tmp_path / "root")


def test__check_model_versions__same_other_or_unrecorded__only_other_refused(
    tmp_path: Path,
) -> None:
    sessions.write_model_versions(tmp_path)
    sessions.check_model_versions(tmp_path)  # the versions that saved it
    sessions.check_model_versions(tmp_path / "unrecorded")  # saved before records

    saved = json.loads((tmp_path / sessions.MODEL_VERSIONS).read_text())
    # Another release of Autofit with the same `core` loads it.
    saved["autofit"] = "0.0.1+" + saved["autofit"].rpartition("+")[2]
    (tmp_path / sessions.MODEL_VERSIONS).write_text(json.dumps(saved))
    sessions.check_model_versions(tmp_path)

    saved["scikit-learn"] = "0.24.2"
    saved["autofit"] = "0.1.0+000000000000"
    (tmp_path / sessions.MODEL_VERSIONS).write_text(json.dumps(saved))

    with pytest.raises(ValueError) as refused:
        sessions.check_model_versions(tmp_path)
    assert "saved with autofit 0.1.0+000000000000, scikit-learn 0.24.2;" in (
        str(refused.value)
    )
    assert "python" not in str(refused.value).split(";")[0]


def _running(root: Path, sid: str, updated: float) -> Path:
    sock = root / f"{sid}.sock"
    sock.write_text("")
    d = _session(
        root, sid, state="fitting", pid=os.getpid(), socket=str(sock), updated=updated
    )
    hold_host_lock(d)
    return d


def test__find_target__no_ref__the_one_running_session_else_refused(
    tmp_path: Path,
) -> None:
    _session(tmp_path, "aa11", state="fitted", updated=300.0)

    none_running = sessions.find_target(None, tmp_path).session_id
    _running(tmp_path, "bb22", updated=100.0)
    one_running = sessions.find_target(None, tmp_path).session_id
    _running(tmp_path, "cc33", updated=200.0)
    with pytest.raises(LookupError, match="2 sessions are running"):
        sessions.find_target(None, tmp_path)

    assert none_running == "aa11"  # the latest, as for reads
    assert one_running == "bb22"  # not the more recently changed finished one
    assert sessions.find_target("bb", tmp_path).session_id == "bb22"
    assert sessions.find_session(None, tmp_path).session_id == "aa11"


def test__model_versions__session_layer_changes__same_hash_core_changes_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "autofit"
    (package / "core").mkdir(parents=True)
    (package / "session").mkdir()
    (package / "core" / "autofit.py").write_text("A = 1\n")
    (package / "session" / "cli.py").write_text("B = 1\n")
    monkeypatch.setattr(sessions, "__file__", str(package / "session" / "sessions.py"))

    before = sessions._source_hash()
    (package / "session" / "cli.py").write_text("B = 2\n")
    after_cli = sessions._source_hash()
    (package / "core" / "autofit.py").write_text("A = 2\n")
    after_core = sessions._source_hash()

    assert before == after_cli != after_core


def test__read_use__lock_released_or_model_saved_since__error_or_none_unless_running(
    tmp_path: Path,
) -> None:
    d = _session(tmp_path, "s", files=("model.pkl",))
    saved = (d / "model.pkl").stat().st_mtime
    use = {"kind": "predict", "data": "/d/new.csv", "ended": None}

    sessions.write_use(d, {**use, "started": saved + 1})
    with sessions.holding_use_lock(d):
        running = sessions.read_use(d)
    # The process that held the lock is gone, the record still unfinished.
    stopped = sessions.read_use(d)
    sessions.write_use(d, {**use, "started": saved - 1})
    with sessions.holding_use_lock(d):
        older_running = sessions.read_use(d)
    older_stopped = sessions.read_use(d)

    assert running is not None and running["running"] and "error" not in running
    assert stopped is not None and not stopped["running"]
    assert stopped["error"] == "it stopped before it finished"
    # A use from before the model was saved again: shown only while it runs.
    assert older_running is not None and older_running["running"]
    assert older_stopped is None


def test__end_use__a_use_starts_between_its_check_and_write__the_later_use_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    d = _session(tmp_path, "s")
    sessions.write_use(d, {"id": "first", "started": 1.0, "ended": None})
    read = sessions._use_record
    later = threading.Thread(
        target=sessions.write_use,
        args=(d, {"id": "later", "started": 2.0, "ended": None}),
    )

    def read_then_start_later(session_dir: Path) -> dict:
        use = read(session_dir)
        later.start()
        later.join(timeout=0.2)  # the start waits for the end's write
        return use

    monkeypatch.setattr(sessions, "_use_record", read_then_start_later)

    sessions.end_use(d, "first", ended=3.0)
    later.join()

    assert json.loads((d / sessions.USE).read_text())["id"] == "later"
