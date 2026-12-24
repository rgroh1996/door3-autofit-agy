"""Post-processing: a step fit on out-of-fold predictions before the metric scores them.

Some metrics score something the model does not predict directly: quadratic
weighted kappa scores whole-number grades, while a regressor predicts values in
between. A post-processing step closes the gap. `fit` learns its few parameters
from predictions and the true target (cut points between the grades, a
temperature for the probabilities), and `transform` applies them.

A session with a step scores everything through it: each experiment, and each
blend the greedy ensemble tries, gets the step fit on the out-of-fold
predictions being scored, so experiments and blends are ranked as they will
predict. The final model fits the step on its own out-of-fold predictions and
applies it to new rows.

The step is fit on the rows it scores, not nested: with a few parameters on
thousands of rows, that makes scores a little optimistic, by about the same
for every experiment.

`fit(y_true, y_pred, y_proba, y_train=None)` returns the step's state; a
`fit` that also takes `metric` (its name) and `objective` (`objective(y_pred,
y_proba)`: the session's metric on these rows, higher is better) gets them;
`transform(state, y_pred, y_proba)` returns the new `(y_pred, y_proba)`. For
regression `y_proba` is None; for classification `y_pred` is the most likely
label and `y_proba` has one column per class in sorted order, as the metric gets
them.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from autofit.core.metrics import _call_metric

# What a metric file's own step is called where the session is shown.
METRIC_FILE_STEP = "the metric file's own fit and transform"


class PostProcess(NamedTuple):
    """A post-processing step: its name, `fit` and `transform`.

    A built-in step also names the built-in metrics it tunes (`metrics`), whether
    it tunes a metric file's metric too (`any_metric_file`), the task it works
    on, and says what it does as the setup, the instructions and the report put it.
    """

    name: str
    fit: Callable
    transform: Callable
    metrics: tuple[str, ...] = ()
    task: str | None = None
    description: str = METRIC_FILE_STEP
    any_metric_file: bool = False


def _first_column(y: ArrayLike) -> np.ndarray:
    """The target the model predicts: the first column of a multi-column `y`."""
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    return np.asarray(y)


# The most grades qwk takes: tuning cut points costs about the square of the
# grade count, once per blend the ensemble tries; a target with more values is a
# quantity, better scored by rmse.
MAX_GRADES = 50


def grades(y: ArrayLike) -> np.ndarray:
    """The sorted grades of an ordinal target: whole numbers, at most `MAX_GRADES`."""
    values = _first_column(y).astype(float)
    values = values[~np.isnan(values)]
    if not len(values) or not np.all(values == np.round(values)):
        raise ValueError(
            "qwk scores whole-number grades (such as 1 to 8): the target has "
            "other values"
        )
    found = np.unique(values)
    if len(found) > MAX_GRADES:
        raise ValueError(
            f"qwk scores up to {MAX_GRADES} grades, and the target has "
            f"{len(found)} different values: score it as a quantity with rmse"
        )
    return found


def _nearest_grade(pred: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Each prediction as the grade nearest to it."""
    if len(classes) == 1:
        return np.full(len(pred), classes[0])
    mids = (classes[:-1] + classes[1:]) / 2
    return classes[np.searchsorted(mids, pred, side="right")]


def _kappa(confusion: np.ndarray) -> float:
    """Quadratic weighted kappa of a confusion matrix (true grade x predicted)."""
    k = len(confusion)
    if k < 2:
        return 1.0
    idx = np.arange(k)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (k - 1) ** 2
    n = confusion.sum()
    expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) / n
    denominator = (weights * expected).sum()
    if denominator == 0:
        return 1.0 if (weights * confusion).sum() == 0 else 0.0
    return float(1 - (weights * confusion).sum() / denominator)


def qwk(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None = None,
    y_train: ArrayLike | None = None,
) -> float:
    """Quadratic weighted kappa between the true grades and the predicted ones.

    The grades are the training target's (`y_train`), weighted by their order,
    as sklearn's `cohen_kappa_score(weights="quadratic", labels=...)` does.
    Predictions between grades count as the grade nearest to them; the
    `cut_points` step learns better boundaries than the halfway points.
    """
    classes = grades(y_true if y_train is None else y_train)
    values = _first_column(y_true).astype(float)
    unknown = ~np.isin(values, classes)
    if unknown.any():
        raise ValueError(
            f"qwk: true values {sorted(set(values[unknown].tolist()))[:5]} are not "
            f"among the training grades {classes.tolist()}"
        )
    truth = np.searchsorted(classes, values)
    pred = np.searchsorted(
        classes, _nearest_grade(np.asarray(y_pred, dtype=float), classes)
    )
    k = len(classes)
    confusion = np.bincount(truth * k + pred, minlength=k * k).reshape(k, k)
    return _kappa(confusion.astype(float))


# ---------------------------------------------------------------------------
# cut_points: the boundaries between grades that maximize quadratic weighted kappa
# ---------------------------------------------------------------------------

# Positions tried per boundary and pass: enough to place a boundary to a fraction
# of a percent of the rows, few enough for the ensemble to fit it per blend.
_CUT_CANDIDATES = 256
_CUT_PASSES = 20


def fit_cut_points(pred: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Boundaries between consecutive grades that maximize kappa on `(pred, y)`.

    Starts from the halfway points and moves one boundary at a time to its best
    position among the predictions, until no move helps. Rows are sorted once;
    the confusion matrix for any boundary is then a difference of cumulative
    class counts, so every candidate position of a boundary is scored at once.
    """
    k = len(classes)
    if k < 2:
        return np.array([])
    n = len(pred)
    order = np.argsort(pred, kind="stable")
    sorted_pred = pred[order]
    truth = np.searchsorted(classes, y[order])
    counts = np.zeros((n + 1, k), dtype=np.int32)
    counts[np.arange(1, n + 1), truth] = 1
    np.cumsum(counts, axis=0, out=counts)  # counts[i]: class counts of the first i rows
    per_class = counts[-1]
    idx = np.arange(k)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (k - 1) ** 2
    # pos[j]: rows before boundary j; grade j takes rows pos[j]..pos[j+1].
    mids = (classes[:-1] + classes[1:]) / 2
    pos = np.concatenate([[0], np.searchsorted(sorted_pred, mids), [n]])
    # A boundary sits between two distinct predictions, or at either end.
    breaks = np.concatenate([[0], np.flatnonzero(np.diff(sorted_pred)) + 1, [n]])

    def kappa_at(pos: np.ndarray) -> float:
        return _kappa((counts[pos[1:]] - counts[pos[:-1]]).T)

    best = kappa_at(pos)
    for _ in range(_CUT_PASSES):
        moved = False
        for j in range(1, k):
            lo, hi = pos[j - 1], pos[j + 1]
            candidates = breaks[(breaks >= lo) & (breaks <= hi)]
            if len(candidates) > _CUT_CANDIDATES:
                pick = np.linspace(0, len(candidates) - 1, _CUT_CANDIDATES)
                candidates = candidates[pick.astype(int)]
            candidates = np.union1d(candidates, [pos[j]])
            confusion = (counts[pos[1:]] - counts[pos[:-1]]).T
            predicted = confusion.sum(axis=0)
            # Disagreement and its expectation without grades j-1 and j, then
            # with them for each candidate position of the boundary between.
            w_low, w_high = weights[:, j - 1], weights[:, j]
            rest = (weights * confusion).sum() - (
                w_low @ confusion[:, j - 1] + w_high @ confusion[:, j]
            )
            below = counts[candidates] - counts[lo]
            above = counts[hi] - counts[candidates]
            observed = rest + below @ w_low + above @ w_high
            w_below, w_above = per_class @ w_low, per_class @ w_high
            expected_rest = (weights * np.outer(per_class, predicted)).sum() - (
                w_below * predicted[j - 1] + w_above * predicted[j]
            )
            n_below, n_above = candidates - lo, hi - candidates
            expected = (expected_rest + w_below * n_below + w_above * n_above) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                kappas = np.where(expected > 0, 1 - observed / expected, -np.inf)
            b = int(np.argmax(kappas))
            if kappas[b] > best + 1e-12:
                best, pos[j], moved = kappas[b], candidates[b], True
        if not moved:
            break
    cuts = []
    for p in pos[1:-1]:
        if p <= 0:
            cuts.append(sorted_pred[0] - 1.0)  # every row above it
        elif p >= n:
            cuts.append(sorted_pred[-1] + 1.0)  # no row above it
        else:
            cuts.append((sorted_pred[p - 1] + sorted_pred[p]) / 2)
    return np.array(cuts, dtype=float)


def _cut_points_fit(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None,
    y_train: ArrayLike | None = None,
) -> dict:
    classes = grades(y_true if y_train is None else y_train)
    pred = np.asarray(y_pred, dtype=float)
    truth = _first_column(y_true).astype(float)
    return {
        "grades": classes.tolist(),
        "cut_points": fit_cut_points(pred, truth, classes).tolist(),
    }


def _cut_points_transform(
    state: dict, y_pred: ArrayLike, y_proba: ArrayLike | None
) -> tuple[np.ndarray, ArrayLike | None]:
    # Whole numbers (`grades`), so the grades come out as integers.
    classes = np.asarray(state["grades"], dtype=float).astype(np.int64)
    cuts = np.asarray(state["cut_points"], dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    return classes[np.searchsorted(cuts, pred, side="right")], y_proba


# ---------------------------------------------------------------------------
# temperature: one scale for the log-probabilities that minimizes log loss
# ---------------------------------------------------------------------------


def _log_proba(proba: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(proba, dtype=np.float32), 1e-15, 1.0))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, truth: np.ndarray) -> float:
    """The scale `b` of the log-probabilities that minimizes log loss.

    The probabilities become `softmax(b * log p)`: below 1 softens them, above
    1 sharpens them. Log loss is convex in `b`, so Newton's method finds it in a
    few steps; a step that does not lower the loss is halved. In float32, with
    one exponential per step: the ensemble fits it once per blend it tries.
    """
    logp = _log_proba(proba)
    true_logp = logp[np.arange(len(truth)), truth]

    def loss_and_steps(b: float) -> tuple[float, float, float]:
        z = np.float32(b) * logp
        top = z.max(axis=1, keepdims=True)
        e = np.exp(z - top)
        total = e.sum(axis=1, keepdims=True)
        q = e / total
        lse = (top + np.log(total))[:, 0]
        mean_logp = (q * logp).sum(axis=1)
        loss = float(np.mean(lse - b * true_logp, dtype=np.float64))
        grad = float(np.mean(mean_logp - true_logp, dtype=np.float64))
        hess = float(
            np.mean((q * logp * logp).sum(axis=1) - mean_logp**2, dtype=np.float64)
        )
        return loss, grad, hess

    b = 1.0
    loss, grad, hess = loss_and_steps(b)
    for _ in range(50):
        if hess <= 1e-12 or abs(grad) < 1e-7:
            break
        step = grad / hess
        while True:
            candidate = float(np.clip(b - step, 0.01, 100.0))
            new = loss_and_steps(candidate)
            if new[0] <= loss or abs(step) < 1e-9:
                break
            step /= 2
        if abs(candidate - b) < 1e-7:
            break
        b, (loss, grad, hess) = candidate, new
    return b


def _temperature_fit(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike,
    y_train: ArrayLike | None = None,
) -> dict:
    classes = np.unique(_first_column(y_true if y_train is None else y_train))
    truth = np.searchsorted(classes, _first_column(y_true))
    return {"scale": fit_temperature(np.asarray(y_proba), truth)}


def _temperature_transform(
    state: dict, y_pred: ArrayLike, y_proba: ArrayLike
) -> tuple[ArrayLike, np.ndarray]:
    # One scale for every class keeps each row's most likely class, so the
    # predicted labels stay as they are.
    tempered = _softmax(np.float32(state["scale"]) * _log_proba(y_proba))
    tempered = tempered.astype(float)
    return y_pred, tempered / tempered.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# threshold: where to call the second of two classes, tuned to the session's metric
# ---------------------------------------------------------------------------

# Label metrics scored from a cut's counts alone: every cut is scored at once.
_COUNTED = ("accuracy", "f1_macro")
# Cuts tried for any other metric, which is called once per cut.
_THRESHOLD_CUTS = 32


def fit_threshold(score: np.ndarray, positive: np.ndarray, metric: str) -> float:
    """The cut on `score` above which a row is called positive, for a counted metric.

    Rows are sorted by score once; calling the top `i` rows positive gives the
    counts of every cut at once, so all of them are scored in one pass.
    """
    n = len(score)
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    tp = np.concatenate([[0], np.cumsum(positive[order])])  # top i rows called yes
    fp = np.arange(n + 1) - tp
    p_total = tp[-1]
    fn = p_total - tp
    tn = (n - p_total) - fp
    if metric == "accuracy":
        value = (tp + tn) / n
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_yes = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
            f1_no = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
        value = (f1_yes + f1_no) / 2
    # A cut falls between two distinct scores, or above or below all of them.
    valid = np.concatenate([[True], ranked[:-1] != ranked[1:], [True]])
    i = int(np.argmax(np.where(valid, value, -np.inf)))
    if i == 0:
        return float(ranked[0])  # no row above it
    if i == n:
        return float(np.nextafter(ranked[-1], -np.inf))  # every row above it
    return float((ranked[i - 1] + ranked[i]) / 2)


def _threshold_by_objective(
    score: np.ndarray, classes: np.ndarray, proba: np.ndarray, objective: Callable
) -> float:
    """The cut, among quantiles of `score`, whose labels score best on `objective`."""
    quantiles = np.quantile(score, np.linspace(0, 1, _THRESHOLD_CUTS + 1))
    cuts = np.unique(np.concatenate([[np.nextafter(score.min(), -np.inf)], quantiles]))
    values = [objective(classes[(score > c).astype(int)], proba) for c in cuts]
    return float(cuts[int(np.argmax(values))])


def _threshold_fit(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike,
    y_train: ArrayLike | None = None,
    metric: str | None = None,
    objective: Callable | None = None,
) -> dict:
    classes = np.unique(_first_column(y_true if y_train is None else y_train))
    proba = np.asarray(y_proba)
    if len(classes) != 2 or proba.shape[1] != 2:
        raise ValueError(
            f"postprocess 'threshold' calls one of two classes, and the target has "
            f"{len(classes)}"
        )
    score = proba[:, 1].astype(float)
    if metric in _COUNTED or objective is None:
        positive = _first_column(y_true) == classes[1]
        cut = fit_threshold(score, positive, metric or "f1_macro")
    else:
        cut = _threshold_by_objective(score, classes, proba, objective)
    return {"classes": classes.tolist(), "threshold": cut}


def _threshold_transform(
    state: dict, y_pred: ArrayLike, y_proba: ArrayLike
) -> tuple[np.ndarray, ArrayLike]:
    classes = np.asarray(state["classes"])
    yes = np.asarray(y_proba)[:, 1] > state["threshold"]
    return classes[yes.astype(int)], y_proba


# The built-in steps, each with the metrics it tunes.
BUILT_IN = {
    "cut_points": PostProcess(
        "cut_points",
        _cut_points_fit,
        _cut_points_transform,
        ("qwk",),
        "regression",
        "cut points between the grades, tuned to maximize QWK",
    ),
    "temperature": PostProcess(
        "temperature",
        _temperature_fit,
        _temperature_transform,
        ("log_loss",),
        "classification",
        "a temperature for the probabilities, tuned to minimize log loss",
    ),
    "threshold": PostProcess(
        "threshold",
        _threshold_fit,
        _threshold_transform,
        _COUNTED,
        "classification",
        "a threshold on the second class's chance, tuned to the session's metric",
        any_metric_file=True,
    ),
}
# Steps that need a given number of classes.
CLASSES_OF = {"threshold": 2}


def describe(postprocess: str | None, metric_file_step: bool = False) -> str | None:
    """What a session's step does, in words: a built-in one's, or the metric file's."""
    if postprocess in BUILT_IN:
        return BUILT_IN[postprocess].description
    return METRIC_FILE_STEP if metric_file_step else None


def fitted_text(name: str | None, state: object) -> str | None:
    """The values a built-in step was fit to, in words; None for another step."""
    if not isinstance(state, dict):
        return None
    if name == "cut_points":
        cuts = ", ".join(f"{c:.3f}" for c in state["cut_points"])
        grades = state["grades"]
        return f"cut points {cuts} between grades {grades[0]:g} to {grades[-1]:g}"
    if name == "temperature":
        return f"temperature scale {state['scale']:.3f} (above 1 sharpens the chances)"
    if name == "threshold":
        return (
            f"calls {state['classes'][1]!r} when its chance is above "
            f"{state['threshold']:.3f}"
        )
    return None


def check_postprocess(
    name: str,
    metric: str | None,
    task: str | None,
    classes: int | None = None,
    *,
    metric_file: bool = False,
) -> None:
    """Refuse a built-in step that does not fit the metric, task or classes.

    `metric_file`: the metric comes from a metric file. A task or class count of
    None is not checked: it is not known yet.
    """
    if name not in BUILT_IN:
        raise ValueError(f"unknown postprocess {name!r}: one of {', '.join(BUILT_IN)}")
    step = BUILT_IN[name]
    if not (metric in step.metrics or (metric_file and step.any_metric_file)):
        tunes = " or ".join(step.metrics) + (
            ", or a metric file's metric that scores labels"
            if step.any_metric_file
            else ""
        )
        given = "a metric file's" if metric_file else metric or "the default metric"
        raise ValueError(
            f"postprocess {name!r} tunes {tunes}, not {given}; a metric file can "
            "define its own fit and transform"
        )
    if task is not None and task != step.task:
        raise ValueError(f"postprocess {name!r} works on {step.task}, not {task}")
    need = CLASSES_OF.get(name)
    if need is not None and classes is not None and classes != need:
        raise ValueError(
            f"postprocess {name!r} needs {need} classes, and the target has {classes}"
        )


def with_postprocess(
    metric_fn: Callable,
    step: PostProcess,
    *,
    metric: str | None = None,
    lower_is_better: bool = False,
) -> Callable:
    """The metric scored after `step` is fit on the predictions it scores.

    `evaluate()` scores each repeat's out-of-fold predictions this way, and the
    greedy ensemble each blend it tries. A step that tunes the session's own
    metric gets it (`call_fit`).
    """
    # A step of the user's could change the predictions in place: they are the
    # session's out-of-fold arrays, saved after scoring, so it gets copies.
    own = step not in BUILT_IN.values()

    def scored(
        y_true: ArrayLike,
        y_pred: ArrayLike,
        y_proba: ArrayLike | None,
        y_train: ArrayLike | None = None,
    ) -> float:
        if own:
            y_pred = np.array(y_pred, copy=True)
            y_proba = None if y_proba is None else np.array(y_proba, copy=True)
        state = call_fit(
            step,
            y_true,
            y_pred,
            y_proba,
            y_train=y_train,
            metric=metric,
            objective=objective_of(metric_fn, y_true, y_train, lower_is_better),
        )
        new_pred, new_proba = step.transform(state, y_pred, y_proba)
        return _call_metric(metric_fn, y_true, new_pred, new_proba, y_train=y_train)

    return scored


def objective_of(
    metric_fn: Callable,
    y_true: ArrayLike,
    y_train: ArrayLike | None,
    lower_is_better: bool,
) -> Callable:
    """The metric on these rows as `objective(y_pred, y_proba)`: higher is better."""
    sign = -1.0 if lower_is_better else 1.0

    def objective(y_pred: ArrayLike, y_proba: ArrayLike | None) -> float:
        return sign * float(
            _call_metric(metric_fn, y_true, y_pred, y_proba, y_train=y_train)
        )

    return objective


def call_fit(
    step: PostProcess,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None,
    **optional: object,
) -> object:
    """A step's `fit`, given each of `optional` only if it takes it.

    `optional`: `y_train`, `metric` and `objective` (the session's metric on
    these rows, higher is better).
    """
    try:
        accepted = inspect.signature(step.fit).parameters
    except (TypeError, ValueError):
        accepted = {}
    kwargs = {k: v for k, v in optional.items() if k in accepted and v is not None}
    return step.fit(y_true, y_pred, y_proba, **kwargs)
