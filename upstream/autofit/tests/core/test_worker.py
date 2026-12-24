"""Tests for the experiment runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from autofit.core import worker as worker_module

WORKER_PY = Path(worker_module.__file__ or "")


# Records the process that executed it.
_PROBE = """
import json, os, sys
from pathlib import Path
out = Path(__file__).with_name("ran.jsonl")
with out.open("a") as f:
    f.write(json.dumps({"pid": os.getpid(), "argv": sys.argv}) + "\\n")
print("probe ran")
"""


def _write_probe(directory: Path, name: str = "train.py", body: str = _PROBE) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / name
    script.write_text(body)
    return script


def _run_runner(script: Path) -> subprocess.CompletedProcess:
    """Run `worker.py <train.py>`, as the `run.py` shim the agent calls does."""
    env = {**os.environ, "PYTHONPATH": str(Path(WORKER_PY).parents[1])}
    return subprocess.run(
        [sys.executable, str(WORKER_PY), str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )


def _runs(script: Path) -> list[dict]:
    log = script.with_name("ran.jsonl")
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def test__runner__runs_the_script_in_process(tmp_path: Path) -> None:
    script = _write_probe(tmp_path / "001_probe")
    result = _run_runner(script)

    assert result.returncode == 0
    assert "probe ran" in result.stdout
    assert len(_runs(script)) == 1


def _records(session_dir: Path) -> list[dict]:
    log = session_dir / "experiments.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def test__runner__missing_script__names_the_short_form_and_logs_nothing(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "003_typo" / "train.py"

    result = _run_runner(missing)

    assert result.returncode == 1
    assert "python run.py" in result.stderr
    # Nothing ran, so there is no experiment to record.
    assert _records(tmp_path) == []


def test__runner__script_fails_before_logging__writes_error_record(
    tmp_path: Path,
) -> None:
    failing = _write_probe(tmp_path / "002_bad", body="raise RuntimeError('boom')")

    result = _run_runner(failing)

    assert result.returncode == 1
    records = _records(tmp_path)
    assert [(r["name"], r["status"]) for r in records] == [("002_bad", "error")]
    assert records[0]["dir"] == str(failing.parent)
    # What went wrong, and where: the agent and the user read it from the record.
    error = records[0]["metrics"]["error"]
    assert error.startswith("script failed before logging a result: RuntimeError: boom")
    assert "(train.py line " in error
    # The agent reads leaderboard.md, not the JSONL, so the failure has to
    # reach it or the lost iteration stays invisible.
    leaderboard = (tmp_path / "leaderboard.md").read_text()
    assert "0 successful, 1 failed" in leaderboard
    assert "002_bad" in leaderboard
    assert "script failed before logging a result" in leaderboard


def test__runner__named_script_fails_before_logging__record_carries_its_name(
    tmp_path: Path,
) -> None:
    body = "raise RuntimeError('boom')\nevaluate(None, experiment_name='user_idea')\n"
    failing = _write_probe(tmp_path / "002_user_idea", body=body)

    _run_runner(failing)

    assert [r["name"] for r in _records(tmp_path)] == ["user_idea"]


def test__runner__budget_refuses_the_run__no_error_record(tmp_path: Path) -> None:
    (tmp_path / "_budget.json").write_text(
        json.dumps({"max_iterations": 1, "metric": "rmse"})
    )
    first = {"name": "baseline", "status": "success", "metrics": {"score": 1.0}}
    (tmp_path / "experiments.jsonl").write_text(json.dumps(first) + "\n")
    body = """
from pathlib import Path
from autofit.core.evaluate import _check_budget
session = Path(__file__).parents[1]
_check_budget(str(session), str(session / "experiments.jsonl"))
"""
    refused = _write_probe(tmp_path / "002_late", body=body)

    result = _run_runner(refused)

    assert result.returncode == 1 and "budget reached" in result.stderr
    assert [r["name"] for r in _records(tmp_path)] == ["baseline"]


def test__runner__approval_on_and_budget_used_up__refused_without_asking(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = tmp_path / "work" / "experiments_x"
    session.mkdir(parents=True)
    (session / "_budget.json").write_text(
        json.dumps({"max_iterations": 1, "metric": "rmse"})
    )
    first = {"name": "baseline", "status": "success", "metrics": {"score": 1.0}}
    (session / "experiments.jsonl").write_text(json.dumps(first) + "\n")
    steering.write_control(tmp_path / "work", approval=True)
    late = _write_probe(session / "002_late")

    result = _run_runner(late)

    assert result.returncode == 1 and "budget reached" in result.stdout
    assert steering.pending(tmp_path / "work") == [] and _runs(late) == []


def test__runner__script_logged_its_own_error__record_not_duplicated(
    tmp_path: Path,
) -> None:
    body = """
from autofit.core.log import log_experiment
from pathlib import Path
log_experiment(
    "mine",
    {"error": "handled"},
    {},
    status="error",
    experiment_dir=Path(__file__).parent,
    log_path=str(Path(__file__).parent.parent / "experiments.jsonl"),
)
raise SystemExit(1)
"""
    failing = _write_probe(tmp_path / "002_bad", body=body)

    assert _run_runner(failing).returncode == 1
    assert [r["name"] for r in _records(tmp_path)] == ["mine"]


def test__write_runner__shim__runs_experiment_without_importing_autofit(
    tmp_path: Path,
) -> None:
    from autofit.core.worker import RUNNER_NAME, write_runner

    runner = write_runner(tmp_path)
    script = _write_probe(tmp_path / "experiments_ab12" / "002_probe")

    # Invoked the way program.md tells the agent to: short relative paths, from
    # the working directory. `import autofit.core` would cost seconds of imports.
    result = subprocess.run(
        [sys.executable, RUNNER_NAME, "experiments_ab12/002_probe/train.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(WORKER_PY).parents[1])},
        timeout=180,
    )

    assert runner.name == RUNNER_NAME
    assert result.returncode == 0
    assert "probe ran" in result.stdout
    assert len(_runs(script)) == 1


def test__runner__experiment_let_through__marked_running_until_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import steering

    work = tmp_path / "work"
    script = work / "experiments_ab" / "005_idea" / "train.py"
    script.parent.mkdir(parents=True)
    script.write_text('experiment_name="idea", description="an idea"\n')
    seen: list[list[dict]] = []

    def run(train_py: str) -> int:
        seen.append(steering.running(work))
        return 0

    monkeypatch.setattr(worker_module, "_run_experiment", run)

    assert worker_module._run(str(script)) == 0
    assert [e["experiment"] for e in seen[0]] == ["005_idea"]
    assert steering.running(work) == []
