"""Cross-LLM Council of Grandmasters: OOF pooling modes & orthogonality analysis.

Extends Autofit's `autofit.core.ensemble.greedy_ensemble` (which searches only
raw linear probability averages) with three pooling geometries:

1. `linear`: standard arithmetic mixture of probabilities `(p_1 + ... + p_k)/k`.
2. `logit`: log-odds (Bayesian log-linear) pooling `sigmoid(mean(logit(p_i)))`,
   invariant to overconfident boundary compression across differently engineered
   TabPFN feature pipelines.
3. `rank`: empirical CDF rank-percentile averaging `mean(rank(p_i) / (N + 1))`,
   directly invariant to monotone calibration shifts across LLM pipelines for
   rank metrics (`roc_auc`, `average_precision`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr

BlendSpace = Literal["linear", "logit", "rank"]
_EPS = 1e-6


def to_blend_space(probas: np.ndarray, space: BlendSpace) -> np.ndarray:
    """Transform probability array `(..., n_samples)` into `space`."""
    arr = np.asarray(probas, dtype=float)
    if space == "linear":
        return arr
    if space == "logit":
        return logit(np.clip(arr, _EPS, 1.0 - _EPS))
    if space == "rank":
        if arr.ndim == 1:
            return rankdata(arr, method="average") / (len(arr) + 1.0)
        out = np.empty_like(arr)
        for idx in np.ndindex(arr.shape[:-1]):
            vec = arr[idx]
            out[idx] = rankdata(vec, method="average") / (len(vec) + 1.0)
        return out
    raise ValueError(f"unknown blend space: {space!r}")


def from_blend_space(avg_space: np.ndarray, space: BlendSpace) -> np.ndarray:
    """Map an average in `space` back to `[0, 1]` probabilities (or scores)."""
    if space == "linear":
        return np.clip(avg_space, 0.0, 1.0)
    if space == "logit":
        return expit(avg_space)
    if space == "rank":
        return np.clip(avg_space, 0.0, 1.0)
    raise ValueError(f"unknown blend space: {space!r}")


@dataclass
class GreedyBlendResult:
    """Outcome of greedy forward OOF selection in a given pooling geometry."""

    space: BlendSpace
    oof_score: float
    weights: dict[str, float]
    selected_order: list[str]
    oof_blend: np.ndarray

    def blend_predictions(self, member_preds: dict[str, np.ndarray]) -> np.ndarray:
        """Apply learned greedy weights to held-out test probability vectors."""
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("empty ensemble weights")
        accum: np.ndarray | None = None
        for name, weight in self.weights.items():
            transformed = to_blend_space(member_preds[name], self.space) * weight
            accum = transformed if accum is None else accum + transformed
        assert accum is not None
        return from_blend_space(accum / total, self.space)


def greedy_select_in_space(
    candidates: dict[str, np.ndarray],
    y_true: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    space: BlendSpace = "linear",
    lower_is_better: bool = False,
    max_size: int = 30,
) -> GreedyBlendResult:
    """Forward greedy OOF selection with replacement in `linear`, `logit`, or `rank`."""
    if not candidates:
        raise ValueError("candidates cannot be empty")
    y_arr = np.asarray(y_true)
    transformed = {
        name: to_blend_space(np.asarray(pred, dtype=float), space)
        for name, pred in candidates.items()
    }
    worst = float("inf") if lower_is_better else float("-inf")

    def improves(new_val: float, old_val: float) -> bool:
        return new_val < old_val if lower_is_better else new_val > old_val

    selected: list[str] = []
    running_sum: np.ndarray | None = None
    best_score = worst

    for _ in range(max_size):
        step_best_name: str | None = None
        step_best_score = worst
        k = len(selected)
        for name, vec in transformed.items():
            avg_vec = (vec if running_sum is None else running_sum + vec) / (k + 1)
            prob_vec = from_blend_space(avg_vec, space)
            val = float(metric_fn(y_arr, prob_vec))
            if improves(val, step_best_score):
                step_best_score = val
                step_best_name = name
        if step_best_name is None or not improves(step_best_score, best_score):
            break
        best_score = step_best_score
        selected.append(step_best_name)
        chosen = transformed[step_best_name]
        running_sum = chosen if running_sum is None else running_sum + chosen

    assert selected and running_sum is not None
    weights: dict[str, float] = {}
    for name in selected:
        weights[name] = weights.get(name, 0.0) + 1.0
    oof_blend = from_blend_space(running_sum / len(selected), space)
    return GreedyBlendResult(
        space=space,
        oof_score=float(best_score),
        weights=weights,
        selected_order=selected,
        oof_blend=oof_blend,
    )


def oof_diversity_matrix(
    oof_by_model: dict[str, np.ndarray],
    y_true: np.ndarray,
) -> dict:
    """Compute pairwise logit Pearson, Spearman rank, and residual correlations."""
    names = list(oof_by_model.keys())
    y_arr = np.asarray(y_true, dtype=float)
    n = len(names)
    logit_corr = np.eye(n)
    rank_corr = np.eye(n)
    resid_corr = np.eye(n)

    logits = {k: to_blend_space(v, "logit") for k, v in oof_by_model.items()}
    resids = {k: np.asarray(v, dtype=float) - y_arr for k, v in oof_by_model.items()}

    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = names[i], names[j]
            lc = float(np.corrcoef(logits[ni], logits[nj])[0, 1])
            rc = float(spearmanr(oof_by_model[ni], oof_by_model[nj]).statistic)
            ec = float(np.corrcoef(resids[ni], resids[nj])[0, 1])
            logit_corr[i, j] = logit_corr[j, i] = lc
            rank_corr[i, j] = rank_corr[j, i] = rc
            resid_corr[i, j] = resid_corr[j, i] = ec

    return {
        "names": names,
        "logit_pearson": logit_corr.tolist(),
        "rank_spearman": rank_corr.tolist(),
        "residual_pearson": resid_corr.tolist(),
    }
