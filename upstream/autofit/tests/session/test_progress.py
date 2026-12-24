from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from autofit.session.progress import ExperimentRow, build_progress, pace


def _record(session: Path, n: int, name: str, score: float | None, **extra) -> dict:
    d = session / f"{n:03d}_{name}"
    if score is None:
        return {
            "name": name,
            "status": "error",
            "metrics": {"error": "ValueError: boom"},
            "dir": str(d),
        }
    metrics = {"score": score, "folds_run": 8, **extra}
    return {"name": name, "status": "success", "metrics": metrics, "dir": str(d)}


def _session(tmp_path: Path, records: list[dict]) -> Path:
    work = tmp_path / "work"
    session = work / "experiments_abc"
    session.mkdir(parents=True)
    (session / "_budget.json").write_text(
        json.dumps(
            {
                "max_iterations": 20,
                "metric": "roc_auc",
                "greater_is_better": True,
            }
        )
    )
    (session / "experiments.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    return work


def test__build_progress__rows_best_and_ensemble(tmp_path: Path) -> None:
    s = tmp_path / "work" / "experiments_abc"
    records = [
        _record(s, 1, "baseline", 0.80, score_ensemble=0.80),
        _record(s, 2, "portfolio_preprocess", 0.805, score_ensemble=0.806),
        _record(s, 3, "tenure_ratio", 0.83, score_ensemble=0.835),
        _record(s, 4, "broken", None),
        _record(s, 5, "drop_flags", 0.829, score_ensemble=0.835),
    ]
    p = build_progress(
        _session(tmp_path, records), session_id="x", phase="agent", llm_cost_usd=0.06
    )

    assert [r.number for r in p.experiments] == [1, 2, 3, 4, 5]
    assert [r.setup for r in p.experiments] == [True, True, False, False, False]
    assert p.best.name == "tenure_ratio"
    assert p.baseline_score == 0.80
    assert p.ensemble_score == 0.835
    assert p.experiments[2].new_best
    assert p.experiments[3].status == "error" and "boom" in p.experiments[3].error
    assert not p.experiments[4].new_best
    # Better than the baseline, best or not; none for the baseline and a failure.
    assert [r.beats_baseline for r in p.experiments] == [None, True, True, None, True]
    assert p.n_done == 5
    assert p.usage.llm_cost_usd == 0.06


def test__build_progress__lower_is_better__beats_baseline_by_the_metric(
    tmp_path: Path,
) -> None:
    s = tmp_path / "work" / "experiments_abc"
    records = [
        _record(s, 1, "baseline", 0.40),
        _record(s, 2, "a", 0.3999),
        _record(s, 3, "b", 0.41),
    ]
    work = _session(tmp_path, records)
    budget = work / "experiments_abc" / "_budget.json"
    budget.write_text(
        json.dumps({**json.loads(budget.read_text()), "greater_is_better": False})
    )

    p = build_progress(work, session_id="x", phase="agent")

    assert [r.beats_baseline for r in p.experiments] == [None, True, False]


def test__build_progress__no_session_yet__empty_snapshot(tmp_path: Path) -> None:
    p = build_progress(tmp_path, session_id="x", phase="setup", metric="rmse")
    assert p.experiments == [] and not p.greater_is_better


def test__build_progress__ensembles_logged__weights_of_the_latest(
    tmp_path: Path,
) -> None:
    s = tmp_path / "work" / "experiments_abc"
    records = [
        _record(s, 1, "baseline", 0.80),
        _record(s, 2, "better", 0.83),
        _record(s, 3, "best", 0.84),
    ]
    records[1]["ensemble"] = {"weights": {"001_baseline": 0.5, "002_better": 0.5}}
    # Picks per bag, as the greedy ensemble logs them: shares are over their sum.
    records[2]["ensemble"] = {"weights": {"002_better": 0.5, "003_best": 1.5}}
    p = build_progress(_session(tmp_path, records), session_id="x", phase="agent")

    assert [r.ensemble_weight for r in p.experiments] == [None, 0.25, 0.75]


def test__build_progress__later_round__only_the_setup_runs_marked(
    tmp_path: Path,
) -> None:
    s = tmp_path / "work" / "experiments_abc"
    records = [
        _record(s, 1, "baseline", 0.80),
        _record(s, 2, "better", 0.83),
        _record(s, 3, "worse", 0.81),
    ]
    work = _session(tmp_path, records)
    (s / "_budget.json").write_text(json.dumps({"max_iterations": 8}))

    p = build_progress(work, session_id="x", phase="agent")

    assert [r.setup for r in p.experiments] == [True, False, False]


def test__build_progress__failed_before_logging__row_named_without_its_number(
    tmp_path: Path,
) -> None:
    s = tmp_path / "work" / "experiments_abc"
    crashed = {**_record(s, 2, "x", None), "name": "002_tenure_ratio"}
    crashed["dir"] = str(s / "002_tenure_ratio")
    records = [_record(s, 1, "baseline", 0.80), crashed]

    p = build_progress(_session(tmp_path, records), session_id="x", phase="agent")

    assert [(r.number, r.name) for r in p.experiments][1] == (2, "tenure_ratio")


def _at(record: dict, ts: float) -> dict:
    """The record as logged at epoch second `ts`."""
    when = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    return {**record, "timestamp": when}


def _logged_session(
    tmp_path: Path, times: list[tuple[str, float]]
) -> list[ExperimentRow]:
    s = tmp_path / "work" / "experiments_abc"
    records = [
        _at(_record(s, i, name, 0.8), ts) for i, (name, ts) in enumerate(times, 1)
    ]
    work = _session(tmp_path, records)
    return build_progress(work, session_id="x", phase="agent").experiments


def test__pace__first_round__from_the_baseline_on(tmp_path: Path) -> None:
    # The baseline logged at 1,100; two experiments of the agent 60 and 180 s later.
    rows = _logged_session(
        tmp_path, [("baseline", 1_100), ("ratio", 1_160), ("bins", 1_280)]
    )

    out = pace(rows, since=1_000, left=5)

    assert out == {"experiments": 2, "seconds_each": 90, "seconds_left": 450}


def test__pace__a_pause_at_a_limit__left_out(tmp_path: Path) -> None:
    # A minute each, but the third waited five hours for a usage limit to reset.
    rows = _logged_session(
        tmp_path,
        [
            ("baseline", 1_100),
            ("ratio", 1_160),
            ("bins", 1_220),
            ("logs", 19_280),
            ("ages", 19_340),
        ],
    )

    out = pace(rows, since=1_000, left=10)

    assert out == {"experiments": 4, "seconds_each": 60, "seconds_left": 600}


def test__pace__later_round__from_its_start(
    tmp_path: Path,
) -> None:
    rows = _logged_session(
        tmp_path,
        [("baseline", 1_100), ("ratio", 1_160), ("bins", 1_280), ("logs", 5_030)],
    )

    out = pace(rows, since=5_000, left=None)

    assert out == {"experiments": 1, "seconds_each": 30, "seconds_left": None}


def test__pace__baseline_only__none(tmp_path: Path) -> None:
    rows = _logged_session(tmp_path, [("baseline", 1_100)])

    assert pace(rows, since=1_000, left=9) is None
