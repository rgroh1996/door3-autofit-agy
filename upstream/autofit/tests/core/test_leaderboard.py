"""Tests for autofit.core.leaderboard."""

from __future__ import annotations

import json
from pathlib import Path

from autofit.core.leaderboard import format_leaderboard, write_leaderboard


def _session(
    tmp_path: Path, records: list[dict], greater_is_better: bool = True
) -> Path:
    (tmp_path / "_budget.json").write_text(
        json.dumps({"greater_is_better": greater_is_better})
    )
    with (tmp_path / "experiments.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return tmp_path


def test__format_leaderboard__no_log__message(tmp_path: Path) -> None:
    assert "No experiments" in format_leaderboard(tmp_path)


def test__format_leaderboard__sorts_best_first_and_flags_leader(tmp_path: Path) -> None:
    session = _session(
        tmp_path,
        [
            {"name": "baseline", "status": "success", "metrics": {"score": 0.80}},
            {
                "name": "winner",
                "status": "success",
                "metrics": {"score": 0.91, "score_ensemble": 0.92},
            },
            {"name": "mid", "status": "success", "metrics": {"score": 0.85}},
        ],
    )
    out = format_leaderboard(session)
    lines = [ln for ln in out.splitlines() if ln.startswith("| 1 ")]
    assert "winner" in lines[0] and "best" in lines[0]
    # higher-is-better: winner (0.91) ranks above mid (0.85) above baseline.
    assert out.index("winner") < out.index("mid") < out.index("baseline")


def test__format_leaderboard__lower_is_better__inverts_order(tmp_path: Path) -> None:
    session = _session(
        tmp_path,
        [
            {"name": "hi", "status": "success", "metrics": {"score": 2.0}},
            {"name": "lo", "status": "success", "metrics": {"score": 1.0}},
        ],
        greater_is_better=False,
    )
    out = format_leaderboard(session)
    assert out.index("lo") < out.index("hi")


def test__format_leaderboard__failed_rows_listed(tmp_path: Path) -> None:
    session = _session(
        tmp_path,
        [
            {"name": "ok", "status": "success", "metrics": {"score": 0.8}},
            {"name": "boom", "status": "error", "metrics": {"error": "ValueError: x"}},
        ],
    )
    out = format_leaderboard(session)
    assert "boom" in out and "ValueError" in out


def test__write_leaderboard__writes_file(tmp_path: Path) -> None:
    session = _session(
        tmp_path, [{"name": "a", "status": "success", "metrics": {"score": 0.5}}]
    )
    path = write_leaderboard(session)
    assert path == session / "leaderboard.md"
    assert "a" in path.read_text()
