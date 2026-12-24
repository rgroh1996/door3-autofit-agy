"""Tests for per-repeat greedy ensembling in autofit.core.ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from autofit.core.ensemble import greedy_ensemble


def _write_experiment(exp_dir: Path, name: str, probas: np.ndarray) -> None:
    """Write an experiment with a (R, n, C) OOF proba stack."""
    run_dir = exp_dir / name
    run_dir.mkdir(parents=True)
    np.save(run_dir / "oof_probas.npy", probas)
    (run_dir / "result.json").write_text(json.dumps({"status": "success"}))


def _accuracy(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean(np.asarray(y) == pred))


def _binary_probas(p1: np.ndarray) -> np.ndarray:
    return np.stack([1 - p1, p1], axis=-1)


def test__greedy_ensemble__per_repeat_stacks__score_is_mean_over_repeats(
    tmp_path: Path,
) -> None:
    y = pd.Series([0, 1, 0, 1])
    exp_dir = tmp_path / "experiments"
    # Candidate A: perfect in repeat 0, half wrong in repeat 1 -> accuracy 0.75.
    a = np.stack(
        [
            _binary_probas(np.array([0.1, 0.9, 0.1, 0.9])),
            _binary_probas(np.array([0.6, 0.4, 0.1, 0.9])),
        ]
    )
    # Candidate B: all wrong in both repeats.
    b_r = _binary_probas(np.array([0.9, 0.1, 0.9, 0.1]))
    b = np.stack([b_r, b_r])
    _write_experiment(exp_dir, "001_a", a)
    _write_experiment(exp_dir, "002_b", b)

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
    )

    assert result is not None
    assert result["weights"] == {"001_a": 1}
    # Mean of per-repeat accuracies (1.0 and 0.5) — accuracy of the
    # repeat-averaged probabilities would be 1.0 instead.
    assert result["score"] == 0.75
    assert result["_avg_oof"].shape == (4, 2)


def test__greedy_ensemble__complementary_candidates__both_selected(
    tmp_path: Path,
) -> None:
    y = pd.Series([0, 1, 0, 1])
    exp_dir = tmp_path / "experiments"
    # Weakly wrong on rows 0-1, confidently right on rows 2-3.
    a_r = _binary_probas(np.array([0.6, 0.4, 0.05, 0.95]))
    # Confidently right on rows 0-1, weakly wrong on rows 2-3: the pairwise
    # probability average is right on every row.
    b_r = _binary_probas(np.array([0.05, 0.95, 0.6, 0.4]))
    _write_experiment(exp_dir, "001_a", np.stack([a_r, a_r]))
    _write_experiment(exp_dir, "002_b", np.stack([b_r, b_r]))

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
    )

    assert result is not None
    assert set(result["weights"]) == {"001_a", "002_b"}
    assert result["score"] == 1.0


def test__greedy_ensemble__single_repeat_stack__works(tmp_path: Path) -> None:
    y = pd.Series([0, 1, 0, 1])
    exp_dir = tmp_path / "experiments"
    good = _binary_probas(np.array([0.1, 0.9, 0.1, 0.9]))[None]
    bad = _binary_probas(np.array([0.9, 0.1, 0.9, 0.1]))[None]
    _write_experiment(exp_dir, "001_good", good)
    _write_experiment(exp_dir, "002_bad", bad)

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
    )

    assert result is not None
    assert result["weights"] == {"001_good": 1}
    assert result["score"] == 1.0


def test__greedy_ensemble__single_candidate__returns_none(tmp_path: Path) -> None:
    y = pd.Series([0, 1])
    exp_dir = tmp_path / "experiments"
    _write_experiment(exp_dir, "001_only", _binary_probas(np.array([0.1, 0.9]))[None])

    assert (
        greedy_ensemble(
            _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
        )
        is None
    )


def test__greedy_ensemble__same_inputs__deterministic(tmp_path: Path) -> None:
    y = pd.Series([0, 1, 0, 1])
    exp_dir = tmp_path / "experiments"
    rng = np.random.default_rng(7)
    for i in range(4):
        p1 = np.clip(y + rng.normal(0, 0.4, 4), 0.01, 0.99)
        _write_experiment(exp_dir, f"00{i + 1}_c", _binary_probas(p1)[None])

    kwargs = dict(experiments_dir=str(exp_dir), lower_is_better=False)
    first = greedy_ensemble(_accuracy, y, **kwargs)
    second = greedy_ensemble(_accuracy, y, **kwargs)

    assert first["weights"] == second["weights"]
    assert first["score"] == second["score"]


def test__greedy_ensemble__noisy_candidates__never_worse_than_the_best_single(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(3)
    y = pd.Series(rng.integers(0, 2, 200))
    exp_dir = tmp_path / "experiments"
    singles = []
    for i in range(6):
        p1 = np.clip(y + rng.normal(0, 0.6, len(y)), 0.01, 0.99)
        _write_experiment(exp_dir, f"00{i + 1}_c", _binary_probas(p1)[None])
        singles.append(_accuracy(y, (p1 > 0.5).astype(int), p1))

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
    )

    assert result is not None and result["score"] >= max(singles)


def test__greedy_ensemble__string_labels__predictions_scored_as_labels(
    tmp_path: Path,
) -> None:
    y = pd.Series(["no", "yes", "no", "yes"])
    exp_dir = tmp_path / "experiments"
    right = _binary_probas(np.array([0.1, 0.9, 0.1, 0.9]))[None]
    wrong = _binary_probas(np.array([0.9, 0.1, 0.9, 0.1]))[None]
    _write_experiment(exp_dir, "001_right", right)
    _write_experiment(exp_dir, "002_wrong", wrong)

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False, y_train=y
    )

    assert result is not None
    assert result["weights"] == {"001_right": 1}
    assert result["score"] == 1.0
    assert result["_avg_oof"].shape == (4, 2)


def _three_candidates(tmp_path: Path) -> tuple[pd.Series, Path]:
    y = pd.Series([0, 1, 0, 1, 0, 1])
    exp_dir = tmp_path / "work" / "experiments"
    good = _binary_probas(np.array([0.1, 0.9, 0.2, 0.8, 0.1, 0.9]))
    weak = _binary_probas(np.array([0.4, 0.6, 0.6, 0.4, 0.4, 0.6]))
    bad = _binary_probas(np.array([0.9, 0.1, 0.8, 0.2, 0.9, 0.1]))
    for name, probas in (("001_good", good), ("002_weak", weak), ("003_bad", bad)):
        _write_experiment(exp_dir, name, probas[None])
    return y, exp_dir


def test__greedy_ensemble__excluded_by_the_user__never_selected(
    tmp_path: Path,
) -> None:
    from autofit import steering

    y, exp_dir = _three_candidates(tmp_path)
    steering.write_control(exp_dir.parent, ensemble={"exclude": ["001_good"]})

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
    )

    assert result is not None and "001_good" not in result["weights"]


def test__greedy_ensemble__pinned_by_the_user__selection_starts_from_it(
    tmp_path: Path,
) -> None:
    from autofit import steering

    y, exp_dir = _three_candidates(tmp_path)
    steering.write_control(exp_dir.parent, ensemble={"pin": ["002_weak"]})

    result = greedy_ensemble(
        _accuracy, y, experiments_dir=str(exp_dir), lower_is_better=False
    )

    assert result is not None and result["weights"]["002_weak"] >= 1.0
    assert "001_good" in result["weights"]
