"""Greedy ensembling over out-of-fold experiment predictions."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from autofit.steering import ensemble_control

BlendSpace = Literal["linear", "logit", "rank"]
_LOGIT_EPS = 1e-6


def _rank_1d(vec: np.ndarray) -> np.ndarray:
    """Average-tie empirical CDF ranks in `(0, 1)`, pure numpy."""
    n = len(vec)
    order = np.argsort(vec, kind="mergesort")
    sorted_v = vec[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_v[1:] != sorted_v[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = n - 1
    avg_ranks = 0.5 * (starts + ends) + 1.0
    group_ids = np.cumsum(diff) - 1
    out = np.empty(n, dtype=float)
    out[order] = avg_ranks[group_ids] / (n + 1.0)
    return out


def _to_space(stack: np.ndarray, space: BlendSpace) -> np.ndarray:
    """Project an OOF stack `(n_repeats, n_rows, ...)` into `space`."""
    if space == "linear":
        return stack
    if space == "logit":
        clipped = np.clip(stack, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
        return np.log(clipped / (1.0 - clipped))
    if space == "rank":
        out = np.empty_like(stack, dtype=float)
        if stack.ndim == 2:
            for r in range(stack.shape[0]):
                out[r] = _rank_1d(stack[r])
        else:
            for r in range(stack.shape[0]):
                for c in range(stack.shape[2]):
                    out[r, :, c] = _rank_1d(stack[r, :, c])
        return out
    raise ValueError(f"unknown blend space {space!r}")


def _from_space(
    avg: np.ndarray, space: BlendSpace, *, is_regression: bool
) -> np.ndarray:
    """Map an averaged stack in `space` back to probability or prediction space."""
    if space == "linear":
        return avg
    if space == "logit":
        probs = 1.0 / (1.0 + np.exp(-avg))
    elif space == "rank":
        probs = np.clip(avg, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
    else:
        raise ValueError(f"unknown blend space {space!r}")
    if not is_regression and probs.ndim == 3 and probs.shape[2] >= 2:
        probs = probs / np.sum(probs, axis=2, keepdims=True)
    return probs


def _greedy_select(
    candidates: dict[str, np.ndarray],
    score_fn: Callable[[np.ndarray], float],
    *,
    lower_is_better: bool,
    max_size: int,
    pinned: list[str] | None = None,
    parallel: bool = False,
    cache: BlendCache | None = None,
    from_space: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[str]:
    """Forward selection with replacement; returns the picked names in order.

    Starts from the `pinned` candidates (the user's), then iteratively adds the
    candidate whose inclusion (simple averaging) most improves score_fn; stops
    when no addition improves. A blend the score function fails on scores as the
    worst, so the search goes on without it. With `parallel`, each step scores
    its candidates in threads; `cache` keeps the score of each blend.
    """
    worst = np.inf if lower_is_better else -np.inf

    def _is_improvement(new_score: float, old_score: float) -> bool:
        return new_score < old_score if lower_is_better else new_score > old_score

    def score(members: list[str], stack: np.ndarray) -> float:
        if cache is not None and (known := cache.get(members)) is not None:
            return known
        try:
            value = float(score_fn(stack))
        except Exception:
            return worst
        if cache is not None:
            cache.put(members, value)
        return value

    best_score = worst
    selected: list[str] = [p for p in pinned or [] if p in candidates]
    running_sum = None
    for name in selected:
        oof = candidates[name]
        running_sum = oof if running_sum is None else running_sum + oof
    project = (lambda x: x) if from_space is None else from_space
    if selected:
        best_score = score(selected, project(running_sum / len(selected)))

    # With a post-processing step each score fits it, so a step's candidates are
    # scored in threads (numpy releases the GIL); other metrics run as before.
    executor = (
        ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
        if parallel
        else None
    )
    try:
        for _ in range(max_size):
            best_candidate = None
            best_candidate_score = worst
            k = len(selected)

            def trial(
                name: str,
                k: int = k,
                base: object = running_sum,
                chosen: list = selected,
            ) -> float:
                oof = candidates[name]
                blend = project((oof if base is None else base + oof) / (k + 1))
                return score([*chosen, name], blend)

            scores = (
                executor.map(trial, candidates) if executor else map(trial, candidates)
            )
            # In candidate order, so ties go to the first as before.
            for name, value in zip(candidates, scores):
                if _is_improvement(value, best_candidate_score):
                    best_candidate_score = value
                    best_candidate = name

            if not _is_improvement(best_candidate_score, best_score):
                break

            best_score = best_candidate_score
            selected.append(best_candidate)
            chosen = candidates[best_candidate]
            running_sum = chosen if running_sum is None else running_sum + chosen
    finally:
        if executor is not None:
            executor.shutdown()

    return selected


class BlendCache:
    """Blend scores kept across the ensemble's reruns, in `_blend_scores.json`.

    The ensemble runs again after every experiment and tries most of the same
    blends; with a post-processing step each score is a fit. A blend's score
    holds while its members' out-of-fold files, the rows and the metric do: the
    key names each member with its file's change time, and a cache for other
    rows or another metric starts empty.
    """

    FILE = "_blend_scores.json"

    def __init__(self, experiments_dir: Path, tokens: dict[str, str], scope: str):
        """Load the scores saved for `scope`; `tokens` name each member's file."""
        self.path = experiments_dir / self.FILE
        self.tokens, self.scope = tokens, scope
        self.scores: dict[str, float] = {}
        try:
            saved = json.loads(self.path.read_text())
            if saved.get("scope") == scope:
                self.scores = dict(saved.get("scores") or {})
        except (OSError, ValueError, AttributeError):
            pass

    def _key(self, members: list[str]) -> str:
        names = "|".join(sorted(self.tokens[m] for m in members))
        return hashlib.sha1(names.encode()).hexdigest()[:20]

    def get(self, members: list[str]) -> float | None:
        """The saved score of the blend of `members`, or None."""
        return self.scores.get(self._key(members))

    def put(self, members: list[str], value: float) -> None:
        """Keep the score of the blend of `members`."""
        self.scores[self._key(members)] = value

    def save(self) -> None:
        """Write the scores for the next rerun."""
        try:
            self.path.write_text(
                json.dumps({"scope": self.scope, "scores": self.scores})
            )
        except OSError:
            pass


def greedy_ensemble(
    metric_fn: Callable,
    y_true: ArrayLike,
    experiments_dir: str = "experiments",
    max_size: int = 50,
    task: str = "classification",
    metric: str = "",
    lower_is_better: bool | None = None,
    y_train: ArrayLike | None = None,
    raw_metric_fn: Callable | None = None,
    space: BlendSpace = "linear",
) -> dict | None:
    """Greedy hill-climbing ensemble over all OOF predictions.

    For classification, uses OOF class probabilities (oof_probas.npy); for
    regression, OOF predictions (oof_preds.npy). The arrays are per-repeat
    stacks (leading repeat axis): an ensemble is scored by averaging member
    predictions within each CV repeat, computing the metric per repeat, and
    averaging the scores — the same convention as the experiments' own scores.

    One run of greedy forward selection (with replacement) on all OOF rows: it
    starts from the best single candidate and adds a member only while the score
    improves, so without pinned members the ensemble never scores worse than the
    best single candidate. A member's weight is how often it was picked.

    Only considers experiments whose OOF arrays match len(y_true). The user's
    controls (`steering.ensemble_control`) leave excluded experiments out and
    start the selection from the pinned ones.
    With `raw_metric_fn`, the metric without the session's post-processing step,
    the chosen blend's score before the step goes in `score_raw` too.
    Returns dict with ensemble composition and score, or None if < 2 candidates.
    """
    exp_dir = Path(experiments_dir)
    if not exp_dir.exists():
        return None

    expected_len = len(y_true)
    is_regression = task == "regression"
    oof_filename = "oof_preds.npy" if is_regression else "oof_probas.npy"

    pinned, excluded = ensemble_control(exp_dir)
    candidates = {}
    tokens = {}
    for run_dir in sorted(exp_dir.iterdir()):
        if run_dir.name in excluded:
            continue
        oof_path = run_dir / oof_filename
        result_path = run_dir / "result.json"
        if not oof_path.exists() or not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        if result.get("status") != "success":
            continue
        stack = np.load(oof_path)
        if stack.shape[1] != expected_len:
            continue
        candidates[run_dir.name] = stack
        tokens[run_dir.name] = f"{run_dir.name}@{oof_path.stat().st_mtime_ns}"

    if len(candidates) < 2:
        return None

    if lower_is_better is None:
        from autofit.core.evaluate import LOWER_IS_BETTER

        _lower_is_better = metric in LOWER_IS_BETTER
    else:
        _lower_is_better = lower_is_better

    from autofit.core.evaluate import _call_metric, class_labels

    if not is_regression:
        classes = class_labels(y_true if y_train is None else y_train)

    def _score(avg_stack: np.ndarray, fn: Callable = metric_fn) -> float:
        scores = []
        for oof_r in avg_stack:
            if is_regression:
                scores.append(_call_metric(fn, y_true, oof_r, None, y_train=y_train))
            else:
                pred_labels = classes[np.argmax(oof_r, axis=1)]
                scores.append(
                    _call_metric(fn, y_true, pred_labels, oof_r, y_train=y_train)
                )
        return float(np.mean(scores))

    if is_regression and space != "linear":
        raise ValueError("logit and rank blend spaces apply to classification only")
    projected = {k: _to_space(v, space) for k, v in candidates.items()}
    unproject = lambda arr: _from_space(arr, space, is_regression=is_regression)  # noqa: E731

    # With a post-processing step (`raw_metric_fn`), each score fits it: blends
    # are scored in threads, and their scores kept for the next rerun.
    with_step = raw_metric_fn is not None
    cache = (
        BlendCache(exp_dir, tokens, f"{metric}|{task}|{expected_len}|{space}")
        if with_step
        else None
    )
    selected = _greedy_select(
        projected,
        _score,
        lower_is_better=_lower_is_better,
        max_size=max_size,
        pinned=pinned,
        parallel=with_step,
        cache=cache,
        from_space=unproject,
    )
    if cache is not None:
        cache.save()
    if not selected:
        return None

    weights: dict[str, float] = {}
    for name in selected:
        weights[name] = weights.get(name, 0.0) + 1.0
    total = sum(weights.values())
    weighted_sum = None
    for name, w in weights.items():
        term = projected[name] * w
        weighted_sum = term if weighted_sum is None else weighted_sum + term
    avg_stack = unproject(weighted_sum / total)

    raw = {}
    if raw_metric_fn is not None:
        raw["score_raw"] = _score(avg_stack, raw_metric_fn)
    known = cache.get(selected) if cache is not None else None
    return {
        "score": known if known is not None else _score(avg_stack),
        **raw,
        "space": space,
        "size": len(weights),
        "weights": weights,
        # best_ensemble_oof_*.npy holds one prediction per row, so the repeat
        # axis is collapsed here.
        "_avg_oof": avg_stack.mean(axis=0),
    }
