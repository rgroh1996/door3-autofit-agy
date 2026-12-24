"""Cross-validated evaluation of TabPFN training scripts and metric helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple

import cloudpickle
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from autofit import diffs, hooks, settings
from autofit.core import pickling, server_cv
from autofit.core.data import load_data
from autofit.core.ensemble import greedy_ensemble
from autofit.core.experiment import new_experiment
from autofit.core.leaderboard import write_leaderboard
from autofit.core.log import log_experiment, update_last_record
from autofit.core.metrics import (
    LOWER_IS_BETTER,
    OUTPUT_TYPES,
    _call_metric,
    regression_output_type,
)
from autofit.core.models import (
    UsageLimitReached,
    allowed_model_classes,
    api_waiting,
    cancel_scope,
    model_names,
)
from autofit.core.postprocess import (
    BUILT_IN,
    PostProcess,
    call_fit,
    check_postprocess,
    objective_of,
    qwk,
    with_postprocess,
)
from autofit.core.unlabeled import providing
from autofit.core.worker import EXPERIMENT_DEADLINE_ENV
from autofit.records import read_budget, read_json, read_records

TASKS = ("classification", "regression")


class BudgetExhausted(Exception):
    """Raised when the experiment budget is reached."""

    pass


class NotThroughTheGate(Exception):
    """An experiment under the user's review or pause that skipped `run.py`'s gate."""


def _check_gate(experiments_dir: str, experiment_dir: str) -> None:
    """Under approval or a pause, an agent's experiment runs only through `run.py`.

    `run.py`'s gate waits for the user and marks what it lets through
    (`steering.mark_running`); a `train.py` run any other way would skip the
    user's decision. The loop's own runs (the baseline, setup) run in the host
    process that owns the controls and need no gate.
    """
    from autofit import steering

    work = Path(experiments_dir).resolve().parent
    control = steering.read_control(work)
    if not (control.get("approval") or control.get("paused")):
        return
    if control.get("owner") == os.getpid():
        return
    name = Path(experiment_dir).name
    if any(e.get("experiment") == name for e in steering.running(work)):
        return
    raise NotThroughTheGate(
        f"The user reviews each experiment or has paused the session, so "
        f"{name} was not run or recorded. Run it as "
        f"`python run.py {Path(experiments_dir).name}/{name}/train.py`: that "
        f"waits for the user's decision."
    )


def _validate_task(task: str) -> None:
    """Reject an unsupported task instead of silently taking a wrong code path."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Supported tasks: {list(TASKS)}.")


def _check_cv_config(
    experiments_dir: str,
    n_splits: int,
    n_repeats: int | str,
    single_fold: bool,
    random_state: int,
    *,
    predefined: bool = False,
) -> None:
    """Reject any evaluate() call that diverges from the session's locked CV setup.

    CV settings are session-level (persisted in _cv_config.json at session
    creation). Letting the agent vary them per-experiment makes scores
    incomparable and invalidates the leaderboard. `random_state` seeds the
    shuffle, so another seed means other validation rows under the same counts.
    With `predefined` folds (a `fold` column) only `single_fold` applies.
    """
    cv_path = Path(experiments_dir) / "_cv_config.json"
    if not cv_path.exists():
        return

    locked = json.loads(cv_path.read_text())
    actual = {
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "single_fold": single_fold,
        "random_state": random_state,
    }
    keys = [k for k in (["single_fold"] if predefined else actual) if k in locked]
    mismatched = {k: (locked[k], actual[k]) for k in keys if locked[k] != actual[k]}
    if mismatched:
        details = ", ".join(
            f"{k}: session={want!r} call={got!r}"
            for k, (want, got) in mismatched.items()
        )
        raise ValueError(
            f"CV setup is locked for this session ({details}). "
            "Do NOT change n_splits, n_repeats, single_fold, or random_state in "
            "evaluate() — leave them at the values already in train.py. Restore "
            "the original values and re-run."
        )


def _check_join_keys(experiments_dir: str, pipeline: Pipeline) -> None:
    """Reject a pipeline whose lookup-table steps join other than the session.

    The session's join keys are locked in _cv_config.json at its start. A step
    given other keys, or none, would pass a keyed table whole, so its `fit()`
    would see the rows of the validation entities.
    """
    from autofit.core.transforms import ExtraTablesTransformer

    cv_path = Path(experiments_dir) / "_cv_config.json"
    if not cv_path.exists():
        return
    locked = json.loads(cv_path.read_text()).get("join_keys")
    if locked is None:
        return
    for step in [pipeline, *pipeline.get_params(deep=True).values()]:
        if not isinstance(step, ExtraTablesTransformer):
            continue
        keys = getattr(step, "join_keys", None)
        if keys != locked:
            raise ValueError(
                f"The lookup tables' join keys are locked for this session: "
                f"{type(step).__name__} has join_keys={keys!r}, the session "
                f"{locked!r}. Pass `join_keys=join_keys`, as train.py sets it, "
                "to every ExtraTablesTransformer and re-run."
            )


def _register_session_modules_by_value(root: Path) -> None:
    """Pickle agent-authored modules by value so `pipeline.pkl` is self-contained.

    An agent can import a transformer from another experiment's `train.py`
    (e.g. `SourceFileLoader("m", ...)` under an ad-hoc module name). Pickled by
    reference, the pipeline then needs that ad-hoc module to exist again at
    ship-time unpickling, which it never does. Registering every module whose
    source lives under the session's working dir makes cloudpickle inline
    their code instead.
    """
    for mod in list(sys.modules.values()):
        file = getattr(mod, "__file__", None)
        if not file or mod.__name__ == "__main__":
            continue
        try:
            path = Path(file).resolve()
        except OSError:
            continue
        if root in path.parents:
            cloudpickle.register_pickle_by_value(mod)


def _modal_oof_indices(experiments_dir: str) -> np.ndarray | None:
    """The most common OOF row-index array across a session's experiments.

    Returns None when no experiment saved `oof_indices.npy`.
    """
    arrays = [
        np.load(p) for p in sorted(Path(experiments_dir).glob("*/oof_indices.npy"))
    ]
    if not arrays:
        return None
    lengths = [len(a) for a in arrays]
    modal_len = max(set(lengths), key=lengths.count)
    return next(a for a in arrays if len(a) == modal_len)


def compute_session_ensemble(
    experiments_dir: str,
    *,
    data_path: str,
    target: str,
    task: str,
    metric: str,
    custom_metric_path: str | None = None,
) -> dict | None:
    """Recompute the greedy ensemble over every experiment dir in a session.

    Used when the ensemble controls change after the last experiment scored
    it. Returns the ensemble dict, or None with fewer than 2 usable candidates.
    """
    _validate_task(task)
    X, y = load_data(_resolve_data_path(data_path, experiments_dir), target=target)
    if isinstance(y, pd.DataFrame) and y.shape[1] > 1:
        valid = y.notna().all(axis=1)
        X = X.loc[valid]
        y = y.loc[valid].reset_index(drop=True)
    log_path = str(Path(experiments_dir) / "experiments.jsonl")
    # OOF arrays hold only the rows CV covered (a strict subset in single-fold
    # sessions); score the ensemble on those rows, like evaluate() does.
    idx = _modal_oof_indices(experiments_dir)
    metric_fn, lower_is_better, raw_fn = session_scorer(
        metric,
        custom_metric_path,
        read_budget(experiments_dir).get("postprocess"),
        X=X,
        rows=idx,
    )
    result = greedy_ensemble(
        metric_fn,
        y if idx is None else y.iloc[idx],
        experiments_dir=experiments_dir,
        task=task,
        metric=metric,
        lower_is_better=lower_is_better,
        y_train=y,
        raw_metric_fn=raw_fn,
    )
    if result is None:
        return None
    avg_oof = result.pop("_avg_oof", None)
    lines = Path(log_path).read_text().strip().splitlines()
    record = json.loads(lines[-1])
    record["metrics"]["score_ensemble"] = result["score"]
    if "score_raw" in result:
        record["metrics"]["score_ensemble_raw"] = result["score_raw"]
    record["ensemble"] = result
    update_last_record(record, log_path=log_path)
    write_leaderboard(experiments_dir, lower_is_better=lower_is_better)
    _save_best_oof(experiments_dir, log_path, metric, result, task, avg_oof)
    return result


def _check_unique_name(log_path: str, experiment_name: str) -> None:
    """Reject a name a successful experiment in this session already used.

    Two successes under one name give the leaderboard and the greedy ensemble
    two rows a reader cannot tell apart. A failed attempt frees its name again.
    """
    log_file = Path(log_path)
    if not log_file.exists():
        return
    for line in log_file.read_text().strip().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("name") == experiment_name and record.get("status") == "success":
            raise ValueError(
                f"experiment_name '{experiment_name}' already belongs to a "
                f"successful experiment in this session. Pick a new name."
            )


def _check_based_on(
    based_on: str | None, experiment_dir: str, experiments_dir: str
) -> None:
    """Warn when `based_on` names no earlier experiment that ran with a script.

    The diffs compare only with those; for any other name they guess the start.
    """
    if based_on is None or based_on == "baseline":
        return
    number = diffs.experiment_number(based_on)
    ran = {Path(r.get("dir") or "").name for r in read_records(experiments_dir)}
    if (
        -1 < number < diffs.experiment_number(Path(experiment_dir).name)
        and based_on in ran
        and (Path(experiments_dir) / based_on / "train.py").is_file()
    ):
        return
    print(
        f"  Warning: based_on={based_on!r} is not an earlier experiment that ran "
        "with a train.py, nor 'baseline'. The diff of this experiment compares it "
        "with the most similar earlier script instead.",
        flush=True,
    )


def _check_budget(experiments_dir: str, log_path: str) -> None:
    """Check the experiment budget before running an experiment."""
    budget_path = Path(experiments_dir) / "_budget.json"
    if not budget_path.exists():
        return

    budget = json.loads(budget_path.read_text())
    max_iterations = budget.get("max_iterations")

    log_file = Path(log_path)
    if not log_file.exists():
        return

    records = []
    for line in log_file.read_text().strip().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    if max_iterations and len(records) >= max_iterations:
        raise BudgetExhausted(
            f"Experiment budget reached ({len(records)}/{max_iterations}). "
            "Do NOT run more experiments. Summarize your findings and stop."
        )


def _average_precision(
    y: ArrayLike, pred: ArrayLike, proba: np.ndarray, y_train: ArrayLike | None = None
) -> float:
    """Average precision for the second of the two sorted classes.

    That class is the one whose chance `proba[:, 1]` holds (as for `roc_auc`), so
    the labels are compared with it: sklearn's default positive label is `1`, which
    with labels {1, 2} would score the chance of class 2 against class 1, and with
    {0, 2} or strings would raise.
    """
    classes = class_labels(y if y_train is None else y_train)
    if len(classes) > 2:
        raise ValueError(
            f"average_precision needs two classes, not {len(classes)}: "
            "use roc_auc_ovr, log_loss or accuracy"
        )
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    score = proba if proba.ndim == 1 else proba[:, 1]
    return average_precision_score(np.asarray(y) == classes[-1], score)


def _rows_sum_to_one(proba: np.ndarray) -> np.ndarray:
    """`proba` in float64 with each row scaled to sum to one.

    TabPFN returns float32 probabilities, and blends of them, whose rows miss one
    by rounding; sklearn's log loss warns about every such call.
    """
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2:
        return proba
    sums = proba.sum(axis=1, keepdims=True)
    return np.divide(proba, sums, out=proba.copy(), where=sums > 0)


METRIC_FUNCTIONS = {
    "accuracy": lambda y, pred, proba: accuracy_score(y, pred),
    "f1_macro": lambda y, pred, proba: f1_score(y, pred, average="macro"),
    # `labels` from the full training class set: a class-incomplete validation fold
    # (e.g. a rare class absent from a temporal holdout) otherwise mismatches the
    # model's proba columns and raises.
    "log_loss": lambda y, pred, proba, y_train=None: log_loss(
        y,
        _rows_sum_to_one(proba),
        labels=np.unique(y if y_train is None else y_train),
    ),
    "roc_auc": lambda y, pred, proba: (
        roc_auc_score(y, proba if proba.ndim == 1 else proba[:, 1])
        if (proba.ndim == 1 or proba.shape[1] == 2)
        else roc_auc_score(y, proba, multi_class="ovr", average="macro")
    ),
    "roc_auc_ovr": lambda y, pred, proba: roc_auc_score(y, proba, multi_class="ovr"),
    "average_precision": _average_precision,
    "rmse": lambda y, pred, proba: mean_squared_error(y, pred) ** 0.5,
    "mae": lambda y, pred, proba: mean_absolute_error(y, pred),
    "r2": lambda y, pred, proba: r2_score(y, pred),
    "qwk": qwk,
}


# ---------------------------------------------------------------------------
# Custom metric helpers
# ---------------------------------------------------------------------------


class _MetricSetupError(ValueError):
    """A metric configuration error must not consume an experiment."""


class CustomMetric(NamedTuple):
    """A metric that is not built in: its function, name and direction."""

    fn: Callable
    name: str
    greater_is_better: bool
    # The one line a metric file says about itself; None for a Python callable.
    description: str | None
    # The file's own post-processing step (its `fit` and `transform`), if any.
    postprocess: PostProcess | None = None
    # The file's `OUTPUT_TYPE`: how a regressor aggregates its predictive
    # distribution for this metric when an experiment does not choose; None
    # leaves it to the mean (`regression_output_type`).
    output_type: str | None = None
    sample_weight_column: str | None = None

    def for_rows(self, X: pd.DataFrame | None, rows: np.ndarray | None) -> Callable:
        """Bind the original rows' weights once for every score on these rows."""
        column = self.sample_weight_column
        if column is None:
            return self.fn
        if X is None or column not in X:
            raise ValueError(f"metric {self.name!r} needs weight column {column!r}")
        values = X[column] if rows is None else X[column].iloc[rows]
        weights = pd.to_numeric(values, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan, copy=True
        )
        if not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
            raise ValueError(
                f"metric {self.name!r} needs finite, non-negative weights in "
                f"{column!r} with at least one positive weight among the scored rows"
            )
        weights.setflags(write=False)
        return partial(self.fn, sample_weight=weights)


def load_custom_metric(path: str | Path) -> CustomMetric:
    """A custom metric from a metric file (`.py`) or the bundle Autofit pickles.

    A metric file defines `NAME`, `GREATER_IS_BETTER`, `DESCRIPTION` (one line on
    what it measures) and `score(y_true, y_pred, y_proba, y_train=None)`. Set
    `SAMPLE_WEIGHT_COLUMN` to pass that column as `sample_weight` to `score`. It
    may define a post-processing step: `fit(y_true, y_pred, y_proba,
    y_train=None)` returning its state and `transform(state, y_pred, y_proba)`
    returning the new `(y_pred, y_proba)` (`autofit.core.postprocess`).
    For regression it may set `OUTPUT_TYPE = "median"` (or `"mean"`, the
    default): the prediction the metric is scored on, the median for an
    MAE-like metric. Loading it runs it, as `evaluate()` runs the pipelines.
    """
    path = Path(path)
    if path.suffix == ".py":
        return _load_metric_module(path)
    with open(path, "rb") as f:
        bundle = cloudpickle.load(f)  # noqa: S301 — written by Autofit
    return CustomMetric(
        bundle["fn"], bundle["name"], bool(bundle.get("greater_is_better", True)), None
    )


def _load_metric_module(path: Path) -> CustomMetric:
    name = f"autofit_metric_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered first, as an import would: dataclasses look their module up there.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except (Exception, SystemExit) as e:
        raise ValueError(
            f"metric file {path.name} failed to load: {type(e).__name__}: {e}"
        ) from e
    name = getattr(module, "NAME", None)
    greater = getattr(module, "GREATER_IS_BETTER", None)
    description = getattr(module, "DESCRIPTION", None)
    fn = getattr(module, "score", None)
    output_type = getattr(module, "OUTPUT_TYPE", None)
    weight_column = getattr(module, "SAMPLE_WEIGHT_COLUMN", None)
    problems = []
    if not isinstance(name, str) or not name.strip():
        problems.append("NAME must be a non-empty string")
    elif name.strip() in METRIC_FUNCTIONS:
        problems.append(f"NAME {name!r} is a built-in metric's name")
    if not isinstance(greater, bool):
        problems.append("GREATER_IS_BETTER must be True or False")
    if not isinstance(description, str) or not description.strip():
        problems.append("DESCRIPTION must be a non-empty string")
    if not callable(fn):
        problems.append("score(y_true, y_pred, y_proba, y_train=None) is missing")
    if weight_column is not None:
        if not isinstance(weight_column, str) or not weight_column.strip():
            problems.append("SAMPLE_WEIGHT_COLUMN must be a non-empty column name")
        elif weight_column.lower() == "fold":
            problems.append("SAMPLE_WEIGHT_COLUMN cannot use the reserved fold column")
    if output_type is not None and output_type not in OUTPUT_TYPES:
        problems.append(
            f"OUTPUT_TYPE must be one of {list(OUTPUT_TYPES)}; got {output_type!r}"
        )
    fit, transform = getattr(module, "fit", None), getattr(module, "transform", None)
    if callable(fit) != callable(transform):
        problems.append(
            "post-processing needs both fit(y_true, y_pred, y_proba, y_train=None) "
            "and transform(state, y_pred, y_proba), or neither"
        )
    if problems:
        raise ValueError(f"metric file {path.name}: " + "; ".join(problems))
    step = None
    if callable(fit):
        # Pickled with its code: the final model applies `transform` to new rows
        # where this module, loaded from a path, cannot be imported by name.
        cloudpickle.register_pickle_by_value(module)
        step = PostProcess(f"{name.strip()} post-processing", fit, transform)
    return CustomMetric(
        fn, name.strip(), greater, description.strip(), step, output_type, weight_column
    )


def _save_output_type(
    pipeline: Pipeline, metric: str, custom_metric_path: str | None
) -> None:
    """Write the aggregation a regression experiment is scored with onto its model.

    The model's own `output_type`, else the metric file's, else the metric's
    (`regression_output_type`). Saved in `pipeline.pkl` and the record's params,
    so the CV, the final model and every ensemble member predict with it.
    """
    model = pipeline.steps[-1][1]
    if "output_type" not in model.get_params(deep=False):
        return  # a model without the parameter predicts its own way
    file_default = (
        load_custom_metric(custom_metric_path).output_type
        if custom_metric_path
        else None
    )
    model.set_params(output_type=regression_output_type(model, metric, file_default))


def file_sha256(path: str | Path) -> str:
    """The content hash that locks a session's metric file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_custom_metric(
    metric: CustomMetric,
    y: pd.Series | pd.DataFrame,
    task: str,
    postprocess: str | None = None,
    *,
    X: pd.DataFrame | None = None,
) -> tuple[float, float]:
    """Refuse a metric that does not score perfect predictions above a constant one.

    Catches a flipped direction, a crash on the inputs `evaluate()` passes, and a
    score that is not a finite number. The model predicts the first column of a
    multi-column `y`; the metric gets all of it, as in `evaluate()`. Returns the
    two scores: perfect, then constant. Also refuses an `OUTPUT_TYPE` on a
    classification metric, which no prediction would use.
    """
    if metric.output_type is not None and task != "regression":
        raise ValueError(
            f"metric {metric.name!r}: OUTPUT_TYPE is for regression metrics only"
        )
    # Rows with a missing target score nothing, in `evaluate()` either.
    valid = y.notna().all(axis=1) if isinstance(y, pd.DataFrame) else y.notna()
    metric = metric._replace(fn=metric.for_rows(X, valid.to_numpy()))
    y = y.loc[valid].reset_index(drop=True)
    first = np.asarray(y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y)
    if task == "regression":
        values = first.astype(float)
        perfect = (values, None)
        constant = (np.full(len(values), values.mean()), None)
        constant_name = "the mean"
    else:
        classes = class_labels(first)
        index = np.searchsorted(classes, first)
        # Near one-hot, so a log of a probability stays finite.
        proba = np.full((len(first), len(classes)), 0.02 / len(classes))
        proba[np.arange(len(first)), index] += 0.98
        shares = np.bincount(index, minlength=len(classes)) / len(first)
        perfect = (first, proba)
        constant = (
            np.full(len(first), classes[np.argmax(shares)]),
            np.tile(shares, (len(first), 1)),
        )
        constant_name = "the class shares as every row's chances"
    scores = []
    for pred, proba in (perfect, constant):
        try:
            value = float(_call_metric(metric.fn, y, pred, proba, y_train=y))
        except Exception as e:
            raise ValueError(
                f"metric {metric.name!r} failed on this target: {type(e).__name__}: {e}"
            ) from e
        if not math.isfinite(value):
            raise ValueError(
                f"metric {metric.name!r} gave {value} on this target, not a finite "
                "number"
            )
        scores.append(value)
    good, bad = scores
    if not (good > bad if metric.greater_is_better else good < bad):
        direction = "higher" if metric.greater_is_better else "lower"
        raise ValueError(
            f"metric {metric.name!r} scores perfect predictions {good:.6g} and "
            f"{constant_name} {bad:.6g}; with GREATER_IS_BETTER = "
            f"{metric.greater_is_better} the perfect ones must score {direction}. "
            "Check the direction and the code."
        )
    step = _pick_postprocess(postprocess, metric.postprocess)
    if step is not None:
        _check_postprocess_speed(metric, step, y, *perfect)
    return good, bad


# The longest a metric file's post-processing may take, fit, transform and score,
# on the whole training target: the greedy ensemble runs it for every blend it
# tries, often more than a thousand times after each experiment.
POSTPROCESS_SECONDS = 0.1


def _check_postprocess_speed(
    metric: CustomMetric,
    step: PostProcess,
    y: pd.Series | pd.DataFrame,
    pred: np.ndarray,
    proba: np.ndarray | None,
) -> None:
    """Refuse a metric file's post-processing that fails or is too slow.

    Timed on noisy predictions: perfect ones take few distinct values, and a step
    that scans them (thresholds, cut points) is fast only there.
    """
    rng = np.random.default_rng(0)
    if proba is None:
        pred = pred + rng.normal(0, float(np.std(pred)) or 1.0, len(pred))
    else:
        proba = (proba + rng.dirichlet(np.ones(proba.shape[1]), len(proba))) / 2
        pred = class_labels(pred)[np.argmax(proba, axis=1)]
    scorer = with_postprocess(
        metric.fn,
        step,
        metric=metric.name,
        lower_is_better=not metric.greater_is_better,
    )
    start = time.monotonic()
    try:
        value = float(scorer(y, pred, proba, y_train=y))
    except Exception as e:
        raise ValueError(
            f"metric {metric.name!r}: its fit and transform failed on this target: "
            f"{type(e).__name__}: {e}"
        ) from e
    seconds = time.monotonic() - start
    if not math.isfinite(value):
        raise ValueError(
            f"metric {metric.name!r} gave {value} after its fit and transform, not "
            "a finite number"
        )
    if seconds > POSTPROCESS_SECONDS:
        raise ValueError(
            f"metric {metric.name!r}: fit, transform and score took {seconds:.2f}s "
            f"on the {len(y)} training rows; the ensemble runs them for every blend "
            "it tries, often more than a thousand times after each experiment, so "
            f"they must take under {POSTPROCESS_SECONDS:g}s"
        )
    _check_step_output(metric, step, y, pred, proba)


def _check_step_output(
    metric: CustomMetric,
    step: PostProcess,
    y: pd.Series | pd.DataFrame,
    pred: np.ndarray,
    proba: np.ndarray | None,
) -> None:
    """Refuse a step whose `transform` returns what `predict` cannot give back.

    One prediction per row; for classification, labels the target has and
    chances in the same shape; for regression, finite numbers.
    """
    state = call_fit(
        step,
        y,
        pred,
        proba,
        y_train=y,
        metric=metric.name,
        objective=objective_of(metric.fn, y, y, not metric.greater_is_better),
    )
    new_pred, new_proba = step.transform(state, pred, proba)
    new_pred = np.asarray(new_pred)
    problem = None
    if len(new_pred) != len(y):
        problem = f"{len(new_pred)} predictions for {len(y)} rows"
    elif proba is not None:
        unknown = set(new_pred.tolist()) - set(class_labels(y).tolist())
        if unknown:
            problem = (
                f"labels the target does not have: {sorted(map(repr, unknown))[:5]}"
            )
        elif new_proba is not None and np.shape(new_proba) != np.shape(proba):
            problem = f"chances of shape {np.shape(new_proba)}, not {np.shape(proba)}"
    elif not np.all(np.isfinite(new_pred.astype(float))):
        problem = "predictions that are not finite numbers"
    if problem:
        raise ValueError(
            f"metric {metric.name!r}: its transform returned {problem}; it must "
            "return what the model predicts: one label of the target per row (and "
            "the chances as given), or one number per row for regression"
        )


def session_metric(experiments_dir: str | Path) -> tuple[str, str | None]:
    """The metric a session scores with, and its metric file's path for a custom one.

    Raises when the metric file is no longer the one the session locked.
    """
    budget = read_budget(experiments_dir)
    file = budget.get("metric_file")
    if not file:
        return budget["metric"], None
    path = Path(experiments_dir).parent / file
    if file_sha256(path) != budget.get("metric_sha256"):
        raise ValueError(
            f"{path} changed since the session started: it is no longer the metric "
            "that scored the experiments"
        )
    return budget["metric"], str(path)


def _check_metric_lock(
    experiments_dir: str,
    metric: str,
    custom_metric_path: str | None,
    postprocess: str | None = None,
) -> None:
    """Reject an evaluate() call that scores another way than the session does.

    `_budget.json` holds the session's metric, the hash of its metric file for a
    custom one, and its post-processing step; it is written once the baseline
    and portfolio runs scored.
    """
    budget = read_budget(experiments_dir)
    if "metric" not in budget:
        return
    want = budget.get("metric_sha256")
    got = file_sha256(custom_metric_path) if custom_metric_path else None
    if (
        metric == budget["metric"]
        and got == want
        and postprocess == budget.get("postprocess")
    ):
        return
    raise ValueError(
        f"The metric is locked for this session: {budget['metric']!r}"
        + (", from its metric file as it was at the start" if want else "")
        + f", postprocess={budget.get('postprocess')!r}. This call has "
        f"metric={metric!r}, custom_metric_path={custom_metric_path!r}, "
        f"postprocess={postprocess!r}. Do NOT change `metric`, `custom_metric_path` "
        "or `postprocess` in evaluate(), nor the metric file: leave them as "
        "train.py has them."
    )


def _pick_postprocess(
    postprocess: str | None, own: PostProcess | None
) -> PostProcess | None:
    """A built-in step by its name, else the metric file's own step (`own`)."""
    if postprocess is None:
        return own
    if own is not None:
        raise ValueError(
            "the metric file has its own fit and transform: leave out postprocess"
        )
    if postprocess not in BUILT_IN:
        raise ValueError(
            f"unknown postprocess {postprocess!r}: one of {', '.join(BUILT_IN)}"
        )
    return BUILT_IN[postprocess]


def session_scorer(
    metric: str,
    custom_metric_path: str | None,
    postprocess: str | None,
    *,
    X: pd.DataFrame | None = None,
    rows: np.ndarray | None = None,
) -> tuple[Callable, bool, Callable | None]:
    """How a session scores out-of-fold predictions: the function and direction.

    With a post-processing step (a built-in one by name, or the metric file's
    own), the metric is scored after the step is fit on the predictions it
    scores (`postprocess.with_postprocess`), and the third value is the metric
    without it, for the score before the step; None without a step.
    """
    own = None
    if custom_metric_path:
        custom = load_custom_metric(custom_metric_path)
        metric_fn = custom.for_rows(X, rows)
        lower_is_better = not custom.greater_is_better
        own = custom.postprocess
    else:
        metric_fn, lower_is_better = _resolve_metric(metric, None)
    step = _pick_postprocess(postprocess, own)
    if step is None:
        return metric_fn, lower_is_better, None
    scored = with_postprocess(
        metric_fn, step, metric=metric, lower_is_better=lower_is_better
    )
    return scored, lower_is_better, metric_fn


def session_postprocess(experiments_dir: str | Path) -> PostProcess | None:
    """The post-processing step a session scores with, or None."""
    budget = read_budget(experiments_dir)
    own = None
    if str(budget.get("metric_file") or "").endswith(".py"):
        _, custom_metric_path = session_metric(experiments_dir)
        own = load_custom_metric(custom_metric_path).postprocess
    return _pick_postprocess(budget.get("postprocess"), own)


def fit_final_postprocess(
    experiments_dir: str | Path,
    weights: dict[str, float],
    *,
    step: PostProcess,
    data_path: str,
    target: str | list[str],
    task: str,
    metric: str | None = None,
    custom_metric_path: str | None = None,
) -> object:
    """The step's state, fit on the out-of-fold predictions of a final model.

    The final model is the experiments in `weights` (one for a single
    experiment), blended as the ensemble blends them. Every repeat's predictions
    count, as rows of their own: each is a prediction the model could have made.
    A step that tunes the session's metric (`metric`, or its metric file) gets it.
    """
    exp_dir = Path(experiments_dir)
    X, y = load_data(_resolve_data_path(data_path, str(exp_dir)), target=target)
    if isinstance(y, pd.DataFrame) and y.shape[1] > 1:
        valid = y.notna().all(axis=1)
        X = X.loc[valid]
        y = y.loc[valid].reset_index(drop=True)
    name = "oof_preds.npy" if task == "regression" else "oof_probas.npy"
    total = sum(weights.values())
    stack = sum(np.load(exp_dir / key / name) * w for key, w in weights.items()) / total
    idx = np.load(exp_dir / next(iter(weights)) / "oof_indices.npy")
    repeats = stack.shape[0]
    rows = np.tile(idx, repeats)
    y_true = y.iloc[rows].reset_index(drop=True)
    if task == "regression":
        y_pred, y_proba = stack.reshape(-1), None
    else:
        y_proba = stack.reshape(-1, stack.shape[-1])
        y_pred = class_labels(y)[np.argmax(y_proba, axis=1)]
    objective = None
    if metric is not None:
        metric_fn, lower_is_better = _resolve_metric(
            metric, custom_metric_path, X=X, rows=rows
        )
        objective = objective_of(metric_fn, y_true, y, lower_is_better)
    return call_fit(
        step, y_true, y_pred, y_proba, y_train=y, metric=metric, objective=objective
    )


def _resolve_metric(
    metric: str,
    custom_metric_path: str | None,
    *,
    X: pd.DataFrame | None = None,
    rows: np.ndarray | None = None,
) -> tuple[Callable, bool]:
    """Resolve a metric name to (metric_fn, lower_is_better).

    When custom_metric_path is provided it takes precedence over the built-in
    METRIC_FUNCTIONS table so that callers can override the default
    implementation.
    """
    if custom_metric_path:
        custom = load_custom_metric(custom_metric_path)
        return custom.for_rows(X, rows), not custom.greater_is_better
    if metric in METRIC_FUNCTIONS:
        return METRIC_FUNCTIONS[metric], metric in LOWER_IS_BETTER
    raise ValueError(
        f"Unknown metric '{metric}'. Either use one of {list(METRIC_FUNCTIONS)} "
        f"or provide custom_metric_path."
    )


class _ExperimentTimeout(Exception):
    pass


# A fit on a table of this many cells runs alone: every fit at once holds its own
# training slice, the pipeline's transformed copy and the upload buffer.
_CELLS_PER_WORKER = 40_000_000


def fit_workers(n_cells: int) -> int:
    """Fits run at once on a table of `n_cells` cells (rows times columns).

    Each fit waits on TabPFN API calls, not local compute, so a small table runs
    `AUTOFIT_FOLD_WORKERS` (default 8) of them together. Every one holds copies
    of the table, so the count falls with its size: 8 up to 5M cells, 4 at 10M,
    one from 40M. On the user's endpoint, no more than the requests it takes at
    once (`endpoints.concurrency`): a fold queued for a request would spend its
    time limit waiting.
    """
    from autofit.core.endpoints import concurrency

    cap = int(os.environ.get("AUTOFIT_FOLD_WORKERS", "8"))
    cap = min(cap, concurrency() or cap)
    return max(1, min(cap, _CELLS_PER_WORKER // max(n_cells, 1)))


# An experiment peaks at about this many times the table's size in memory for
# each fold in flight (`fit_workers`): the table, the fold's slices and
# transformed copies, and the upload's frame and parquet.
_PEAK_TABLE_COPIES = 13


class TableTooLarge(MemoryError):
    """A table whose experiments would need more memory than the machine has."""


def _check_memory(X: pd.DataFrame, n_folds: int) -> None:
    """Raise `TableTooLarge` if an experiment on `X` would not fit in memory.

    Measured in bytes, so long text counts whatever the number of cells, for
    each of the `n_folds` folds that run at once. Compared with the machine's physical
    memory, not what is free now, so it refuses only a table that cannot fit;
    skipped where the size is unknown.
    """
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return
    size = int(X.memory_usage(deep=True).sum())
    in_flight = max(1, min(fit_workers(X.size), n_folds))
    need = _PEAK_TABLE_COPIES * in_flight * size
    if need > total:
        fewer = "rows or columns"
        if in_flight > 1:  # fewer folds hold fewer at once
            fewer = f"folds (it runs {in_flight} at once), rows or columns"
        raise TableTooLarge(
            f"an experiment on this table ({len(X):,} rows, {X.shape[1]:,} "
            f"columns, {size / 1e9:.1f} GB in memory) needs "
            f"about {need / 1e9:.0f} GB of memory, more than this machine's "
            f"{total / 1e9:.0f} GB. Start again with fewer {fewer}."
        )


# Kept free of the agent's command limit for the upload before a server job and
# for scoring after it, so the experiment still returns a record.
_COMMAND_MARGIN_S = 300


def predict_workers(n_cells: int, n_members: int) -> int:
    """Ensemble members that predict at once on a table of `n_cells` cells.

    `fit_workers` keeps fits to one from 40M cells. A prediction mostly waits on
    the TabPFN API, so up to 50M cells it runs at least 4 members together (a
    200,000-row, 200-column file: 27 minutes one by one, 7.5 four at a time).
    Each member holds about three copies of the table while it predicts, so the
    floor falls with size: 2 up to 100M cells, 1 above. On the user's endpoint,
    no more than the requests it takes at once, as for `fit_workers`.
    """
    from autofit.core.endpoints import concurrency

    floor = 4 if n_cells <= 50_000_000 else 2 if n_cells <= 100_000_000 else 1
    # `fit_workers` is already capped at the endpoint's concurrency; the floor too.
    floor = min(floor, concurrency() or floor)
    return max(1, min(n_members, max(fit_workers(n_cells), floor)))


def _server_job_timeout(timeout: float, n_folds: int) -> float:
    """How long one server job for `n_folds` folds may take: `timeout` per fold.

    Capped under the limit of the agent's command the experiment runs in
    (`AUTOFIT_BASH_TIMEOUT_SECONDS`, an hour by default): past it the command is
    killed and the experiment leaves no record. `_command_deadline` caps it by
    the time the command has left.
    """
    limit = float(os.environ.get("AUTOFIT_BASH_TIMEOUT_SECONDS", 60 * 60))
    return max(timeout, min(timeout * n_folds, limit - _COMMAND_MARGIN_S))


def _command_deadline() -> float | None:
    """When a server job must end (`time.time()`) for the experiment to record it.

    The worker's command deadline less the margin; None outside a worker.
    """
    deadline = os.environ.get(EXPERIMENT_DEADLINE_ENV)
    return float(deadline) - _COMMAND_MARGIN_S if deadline else None


def _run_folds_in_parallel(
    run_fold: Callable[[np.ndarray, np.ndarray], np.ndarray],
    folds: list[tuple[int, int, int, np.ndarray, np.ndarray]],
    *,
    n_repeats: int,
    timeout: int,
    n_cells: int,
) -> list[np.ndarray]:
    """Run `run_fold(train_idx, val_idx)` for every fold on a thread pool.

    `timeout` bounds one fold, so the experiment gets `timeout` per wave of
    `fit_workers(n_cells)` folds. Time spent backing off from the API rate limit does
    not count. On an overrun, pending folds are canceled and `_ExperimentTimeout` is
    raised; running folds make no further API call or retry, and the call in
    flight is not waited for. A stop (`hooks.check_stop`) ends it the same way
    with `hooks.Stopped`. The first failing fold raises its error.
    """
    hooks.check_stop()  # before any fold calls the API
    workers = min(fit_workers(n_cells), len(folds))
    deadline = time.monotonic() + timeout * math.ceil(len(folds) / workers)
    executor = ThreadPoolExecutor(max_workers=workers)
    ended = threading.Event()

    def run(train_idx: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
        with cancel_scope(ended):
            return run_fold(train_idx, val_idx)

    # In the caller's context: its TabPFN (`settings.using`).
    futures = {
        executor.submit(settings.run_in_context(run), train_idx, val_idx): i
        for i, (_, _, _, train_idx, val_idx) in enumerate(folds)
    }
    outputs: list[np.ndarray | None] = [None] * len(folds)
    pending = set(futures)
    try:
        last = time.monotonic()
        while pending:
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            if api_waiting():
                deadline += now - last
            last = now
            for future in done:
                i = futures[future]
                outputs[i] = future.result()
                repeat_idx, fold_idx, n_folds, _, _ = folds[i]
                print(
                    f"  Repeat {repeat_idx + 1}/{n_repeats} "
                    f"Fold {fold_idx + 1}/{n_folds} done",
                    flush=True,
                )
            if pending and now > deadline:
                raise _ExperimentTimeout("Experiment exceeded time limit")
            if pending:
                hooks.check_stop()
    finally:
        ended.set()
        executor.shutdown(wait=False, cancel_futures=True)
    return outputs


def _auto_n_repeats(n: int) -> int:
    """Pick repeated-CV count based on dataset size (fold count kept constant)."""
    if n < 2500:
        return 5
    if n < 10_000:
        return 3
    if n < 30_000:
        return 2
    return 1


def transform_steps(features: Pipeline, X: object) -> object:
    """`X` through the fitted steps of `features`, one at a time.

    `Pipeline.transform` refuses a pipeline whose last step has no fitted
    attributes (none ending in `_`), and many custom transformers store nothing in
    `fit`, so the steps are applied directly.
    """
    for _, step in features.steps:
        if step is not None and step != "passthrough":
            X = step.transform(X)
    return X


# Rows the check below fits the steps on and transforms: enough for every group
# to have rows in both halves, few enough to cost seconds.
_ROWWISE_FIT_ROWS = 10_000
_ROWWISE_CHECK_ROWS = 2_000


class RowDependentFeatures(ValueError):
    """A step's features for a row change with the other rows transformed with it."""


def _as_frame(out: object) -> pd.DataFrame:
    """A step's output as a DataFrame with a plain index, for comparing."""
    if hasattr(out, "toarray"):  # a sparse matrix
        out = out.toarray()
    frame = out if isinstance(out, pd.DataFrame) else pd.DataFrame(np.asarray(out))
    return frame.reset_index(drop=True)


def _differing_columns(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    """The columns whose values differ between `a` and `b` (same rows, same order).

    Compared by position, so repeated column names work. Values are compared as
    floats when both columns are numeric, else as objects: categories that only
    one side has, and `pd.NA`, compare like any other value.
    """
    if [str(c) for c in a.columns] != [str(c) for c in b.columns]:
        return sorted({str(c) for c in a.columns} ^ {str(c) for c in b.columns}) or [
            "(column order)"
        ]
    if len(a) != len(b):
        return sorted({str(c) for c in a.columns})
    differing = []
    for i, col in enumerate(a.columns):
        x, z = a.iloc[:, i], b.iloc[:, i]
        numeric = all(
            pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v)
            for v in (x, z)
        )
        if numeric:
            same = np.allclose(
                x.to_numpy(dtype=float, na_value=np.nan),
                z.to_numpy(dtype=float, na_value=np.nan),
                rtol=1e-6,
                atol=1e-9,
                equal_nan=True,
            )
        else:
            xo, zo = x.to_numpy(dtype=object), z.to_numpy(dtype=object)
            x_na, z_na = pd.isna(xo), pd.isna(zo)
            both = ~x_na & ~z_na
            same = bool(
                np.array_equal(x_na, z_na)
                and all(p == q for p, q in zip(xo[both], zo[both]))
            )
        if not same:
            differing.append(str(col))
    return differing


def _row_dependent_columns(
    pipeline: Pipeline,
    X: object,
    y: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    unlabeled: bool = False,
) -> list[str]:
    """The columns a step computes from the other rows passed with a row.

    The steps before the model are fit on (a sample of) the first fold's training
    rows, then transform (a sample of) its validation rows twice whole, and as
    two halves of alternating rows, so each group has rows in both. A column that
    comes out the same twice whole but differs in a half depends on what is
    predicted together (per-group counts or means taken in `transform`): a caller
    that predicts one row at a time would get features cross-validation never
    scored. Random columns (different every call), and steps that fail on fewer
    rows, are not judged here.
    """
    if not isinstance(X, pd.DataFrame) or len(pipeline.steps) < 2:
        return []
    features = clone(pipeline)[:-1]
    rng = np.random.default_rng(0)
    fit_rows = np.sort(
        rng.choice(train_idx, min(len(train_idx), _ROWWISE_FIT_ROWS), replace=False)
    )
    rows = np.sort(
        rng.choice(val_idx, min(len(val_idx), _ROWWISE_CHECK_ROWS), replace=False)
    )
    if len(rows) < 4:
        return []
    try:
        # As in the folds: with a test set the steps also see the rows to predict.
        with providing(X.iloc[rows] if unlabeled else None):
            features.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        whole = _as_frame(transform_steps(features, X.iloc[rows]))
        again = _as_frame(transform_steps(features, X.iloc[rows]))
        halves = [
            _as_frame(transform_steps(features, X.iloc[rows[start::2]]))
            for start in (0, 1)
        ]
    except Exception:
        return []  # the folds run the steps and report their errors
    if list(whole.columns) != list(again.columns):
        return []  # its columns change on every call: not judged here
    random = set(_differing_columns(whole, again))
    differing: set[str] = set()
    for start, half in zip((0, 1), halves):
        part = whole.iloc[start::2].reset_index(drop=True)
        differing |= set(_differing_columns(part, half)) - random
    return sorted(differing)


def class_labels(y_train: ArrayLike) -> np.ndarray:
    """The training classes in the order of the probability columns.

    Classifiers sort their classes (`classes_`, and the `labels` the log-loss
    metric uses), so `class_labels(y)[np.argmax(proba, axis=1)]` is each row's
    predicted label, which label metrics compare with the true labels.
    """
    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.iloc[:, 0]
    return np.unique(np.asarray(y_train))


def _per_repeat_scores(
    metric_fn: Callable,
    all_y: ArrayLike,
    oof_preds: np.ndarray | None,
    oof_probas: np.ndarray | None,
    *,
    is_classification: bool,
    y_train: ArrayLike | None,
) -> list[float]:
    """The metric per CV repeat, each scored on that repeat's own OOF predictions.

    Consumes the persisted per-repeat stacks (already restricted to covered
    rows): oof_probas is (R, n, C) for classification, oof_preds is (R, n) for
    regression.
    """
    stack = oof_probas if is_classification else oof_preds
    if is_classification:
        classes = class_labels(all_y if y_train is None else y_train)
    scores = []
    for r in range(len(stack)):
        if is_classification:
            probas_r = oof_probas[r]
            preds_r = classes[np.argmax(probas_r, axis=1)]
        else:
            probas_r = None
            preds_r = oof_preds[r]
        scores.append(
            float(_call_metric(metric_fn, all_y, preds_r, probas_r, y_train=y_train))
        )
    return scores


def _extract_fold_column(X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray | None]:
    """If X has a `fold` column (case-insensitive), pop it and return its values.

    Returns `(X_without_fold, fold_values)`. `fold_values` is `None` when
    no fold column is present. The column is dropped so it never leaks into
    the model as a feature.
    """
    matches = [c for c in X.columns if str(c).lower() == "fold"]
    if not matches:
        return X, None
    fold_col = matches[0]
    fold_values = X[fold_col].to_numpy()
    return X.drop(columns=[fold_col]), fold_values


def _predefined_fold_splits(
    fold_values: np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(train_idx, val_idx)` for each unique non-negative fold value.

    Rows with negative fold values are always assigned to train and never
    appear in a validation set.
    """
    unique = sorted({int(v) for v in fold_values if v >= 0})
    if not unique:
        raise ValueError(
            "fold column has no non-negative values; nothing to validate on."
        )
    for f in unique:
        val_idx = np.where(fold_values == f)[0]
        train_idx = np.where(fold_values != f)[0]
        yield train_idx, val_idx


def _resolve_output_paths(
    experiment_dir: str | None,
    experiments_dir: str | None,
    log_path: str | None,
    experiment_name: str,
    main_file: str | None,
) -> tuple[str, str, str]:
    """Resolve where an experiment writes its artifacts and the session log.

    The agent writes a self-contained `train.py` into its experiment
    directory and calls `evaluate()` with no path arguments; the three
    locations are then recovered from the running script — the experiment
    directory is the script's directory, the session directory its parent,
    and the log is `experiments.jsonl` in the session. Any explicitly
    passed path overrides inference (e.g. the in-process baseline run).
    """
    if experiment_dir is None:
        if main_file is not None:
            experiment_dir = str(Path(main_file).resolve().parent)
        else:
            exp_path = new_experiment(
                experiment_name, experiments_dir=experiments_dir or "experiments"
            )
            experiment_dir = str(exp_path.parent)
    if experiments_dir is None:
        experiments_dir = str(Path(experiment_dir).parent)
    if log_path is None:
        log_path = str(Path(experiments_dir) / "experiments.jsonl")
    return experiment_dir, experiments_dir, log_path


def _resolve_data_path(data_path: str, experiments_dir: str) -> str:
    """Anchor a relative data path to the working directory holding the data.

    The template passes `train.csv`, which every experiment script inherits,
    so it has to resolve the same whether the script runs through `run.py` or
    from a shell that moved elsewhere.
    """
    if Path(data_path).is_absolute():
        return data_path
    return str(Path(experiments_dir).parent / data_path)


def evaluate(
    pipeline: Pipeline,
    *,
    data_path: str | None = None,
    X: pd.DataFrame | None = None,
    y: pd.Series | pd.DataFrame | None = None,
    target: str | list[str] = "target",
    task: str,
    metric: str,
    custom_metric_path: str | None = None,
    postprocess: str | None = None,
    experiment_name: str,
    description: str = "",
    based_on: str | None = None,
    experiment_dir: str | None = None,
    n_splits: int = 8,
    n_repeats: int | str = 1,
    single_fold: bool = False,
    random_state: int = 42,
    experiments_dir: str | None = None,
    log_path: str | None = None,
    timeout: int = 1800,
) -> dict:
    """Run cross-validated evaluation on a pipeline and log results.

    Runs `n_repeats` rounds of stratified/plain KFold (different seeds per
    repeat), computes the metric per repeat, and reports the mean score
    across repeats (with the per-repeat scores in `score_per_repeat`).
    `n_repeats="auto"` scales with sample size: 5 for n<2500, 3 for
    n<10000, 2 for n<30000, 1 otherwise (default is 1). Data is loaded
    internally to prevent leakage.

    Stores the per-repeat OOF stack (predict_proba for classification,
    predictions for regression) as the single OOF artifact per experiment.
    After each run, attempts a greedy ensemble over all previous experiments.

    If `single_fold=True`, only the first fold of a single repeat is run
    (`n_repeats` is ignored).

    `postprocess` names a built-in post-processing step (`cut_points` for
    `qwk`, `temperature` for `log_loss`, `threshold` for two-class `accuracy`,
    `f1_macro` or a label-scoring metric file); it, or the metric file's own
    `fit` and `transform`, is fit on each repeat's out-of-fold predictions
    before the metric scores them, and on each blend the ensemble tries.

    `based_on` names the experiment folder the script started from (`004_bins`),
    or `baseline` for the template. The diffs the user sees read it from the
    script; here it is only checked.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline, got {type(pipeline).__name__}")

    _validate_task(task)
    _validate_model(pipeline)

    if postprocess is not None:
        check_postprocess(
            postprocess, metric, task, metric_file=custom_metric_path is not None
        )
    if task == "regression":
        _save_output_type(pipeline, metric, custom_metric_path)

    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    experiment_dir, experiments_dir, log_path = _resolve_output_paths(
        experiment_dir, experiments_dir, log_path, experiment_name, main_file
    )

    _check_budget(experiments_dir, log_path)
    _check_metric_lock(experiments_dir, metric, custom_metric_path, postprocess)
    _check_gate(experiments_dir, experiment_dir)
    _check_unique_name(log_path, experiment_name)
    _check_based_on(based_on, experiment_dir, experiments_dir)

    start_time = time.monotonic()

    if X is not None and y is not None:
        X = pd.DataFrame(X).reset_index(drop=True)
        if isinstance(y, pd.DataFrame):
            y = y.reset_index(drop=True)
        else:
            y = pd.Series(y).reset_index(drop=True)
    elif data_path is not None:
        X, y = load_data(_resolve_data_path(data_path, experiments_dir), target=target)
    else:
        raise ValueError("Either (X, y) or data_path must be provided")

    X, fold_values = _extract_fold_column(X)
    use_predefined_folds = fold_values is not None
    _check_cv_config(
        experiments_dir,
        n_splits,
        n_repeats,
        single_fold,
        random_state,
        predefined=use_predefined_folds,
    )
    _check_join_keys(experiments_dir, pipeline)

    if use_predefined_folds:
        # Predefined splits are deterministic — repeats and KFold's n_splits are
        # ignored. The number of folds is set by the unique non-negative values
        # in the fold column.
        n_repeats = 1
        print(
            f"  Using predefined folds from 'fold' column: "
            f"{sorted({int(v) for v in fold_values if v >= 0})} "
            f"(negative values pinned to train)"
        )
    elif n_repeats == "auto":
        n_repeats = _auto_n_repeats(len(X))
    if single_fold:
        n_repeats = 1

    _register_session_modules_by_value(Path(experiments_dir).resolve().parent)
    saved = pickling.dumps(pipeline)
    try:
        # The final model loads it in the session's process, not in train.py.
        pickling.loads_elsewhere(saved)
    except Exception as e:
        raise RuntimeError(
            "The pipeline does not load outside train.py, where the final model "
            f"is built ({type(e).__name__}: {e}). Something in it is saved by "
            "its name in train.py rather than by its code. Write such helpers "
            "as plain `def` functions or as methods of a transformer class, and "
            "run the experiment again."
        ) from e
    (Path(experiment_dir) / "pipeline.pkl").write_bytes(saved)

    params = {}
    for name, step in pipeline.steps:
        step_params = step.get_params()
        params[name] = {k: _safe_value(v) for k, v in step_params.items()}

    _multi_col_y = isinstance(y, pd.DataFrame) and y.shape[1] > 1

    if _multi_col_y:
        valid = y.notna().all(axis=1)
        if not valid.all():
            y = y.loc[valid].reset_index(drop=True)
            X = X.loc[valid].reset_index(drop=True)
            if fold_values is not None:
                fold_values = fold_values[valid.to_numpy()]

    y_for_split = y.iloc[:, 0] if _multi_col_y else y
    y_for_model = y.iloc[:, 0] if _multi_col_y else y

    lower_is_better = None
    try:
        n = len(X)
        covered_mask = np.zeros(n, dtype=bool)
        is_classification = task == "classification"
        folds: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
        for repeat_idx in range(n_repeats):
            seed = random_state + repeat_idx
            if use_predefined_folds:
                splits = list(_predefined_fold_splits(fold_values))
            elif is_classification:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                splits = list(cv.split(X, y_for_split))
            else:
                cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
                splits = list(cv.split(X, y_for_split))
            if single_fold:
                splits = splits[:1]
            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                folds.append((repeat_idx, fold_idx, len(splits), train_idx, val_idx))
                covered_mask[val_idx] = True

        all_idx = np.flatnonzero(covered_mask)
        try:
            metric_fn, lower_is_better, raw_fn = session_scorer(
                metric, custom_metric_path, postprocess, X=X, rows=all_idx
            )
        except ValueError as exc:
            raise _MetricSetupError(str(exc)) from exc
        _check_memory(X, len(folds))  # before any fold is transformed
        # With a fixed test set, each fold's steps also see its validation rows,
        # without the target (`unlabeled_rows`), as the final model sees the test
        # set: the score shows what statistics from those rows add.
        unlabeled = bool(
            read_json(Path(experiments_dir) / "_cv_config.json").get("test_set")
        )
        row_dependent = _row_dependent_columns(
            pipeline,
            X,
            y_for_model,
            folds[0][3],
            folds[0][4],
            unlabeled=unlabeled,
        )
        if row_dependent:
            shown = ", ".join(row_dependent[:8]) + (
                " …" if len(row_dependent) > 8 else ""
            )
            raise RowDependentFeatures(
                "A step computes a row's features from the other rows transformed "
                f"with it: {shown} came out different when the same validation rows "
                "were transformed in two halves instead of all at once. Predicting "
                "one row at a time would give features cross-validation never "
                "scored. Learn such statistics (per-group counts, means, ranks; the "
                "set of values) in `fit()` from the training rows"
                + (" and `unlabeled_rows()`" if unlabeled else "")
                + " and look them up in `transform()`."
            )

        def run_fold(train_idx: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
            model = clone(pipeline)
            X_val = X.iloc[val_idx]
            with providing(X_val if unlabeled else None):
                model.fit(X.iloc[train_idx], y_for_model.iloc[train_idx])
            if is_classification:
                return model.predict_proba(X_val)
            # The model's own predict, which uses its saved output_type.
            return model.steps[-1][1].predict(transform_steps(model[:-1], X_val))

        fold_outputs, cv_meta = None, None
        if server_cv.enabled() and server_cv.supported(pipeline):
            # One server job for every fold. The server runs a job's folds one
            # after the other, so the job gets `timeout` for each. A job the
            # server refuses or fails runs fold by fold instead; one that runs out
            # of time or past the account's token limit ends the experiment.
            workers = fit_workers(X.size)
            try:
                fold_outputs, cv_meta = server_cv.cross_val_predict_splits(
                    pipeline,
                    X,
                    y_for_model,
                    folds,
                    is_classification=is_classification,
                    workers=workers,
                    timeout_s=_server_job_timeout(timeout, len(folds)),
                    deadline=_command_deadline(),
                    unlabeled=unlabeled,
                )
            except server_cv.JobTimeout as e:
                raise _ExperimentTimeout("Experiment exceeded time limit") from e
            except UsageLimitReached:
                raise  # every fold on its own would be refused too
            except Exception as e:
                print(
                    f"  Server CV not used ({type(e).__name__}: {str(e)[:200]}); "
                    "running the folds one by one.",
                    flush=True,
                )
        if fold_outputs is None:
            fold_outputs = _run_folds_in_parallel(
                run_fold, folds, n_repeats=n_repeats, timeout=timeout, n_cells=X.size
            )
        if cv_meta is not None:
            print(
                f"  Server CV: {len(folds)} folds, steps fitted in "
                f"{cv_meta['prepare_s']}s, job {cv_meta['job_s']}s",
                flush=True,
            )

        repeat_preds = [np.full(n, np.nan, dtype=float) for _ in range(n_repeats)]
        repeat_probas: list[np.ndarray] = []
        if is_classification:
            n_classes = fold_outputs[0].shape[1]
            repeat_probas = [
                np.full((n, n_classes), np.nan, dtype=float) for _ in range(n_repeats)
            ]
        for (repeat_idx, _, _, _, val_idx), output in zip(folds, fold_outputs):
            if is_classification:
                repeat_probas[repeat_idx][val_idx] = output
                repeat_preds[repeat_idx][val_idx] = np.argmax(output, axis=1)
            else:
                repeat_preds[repeat_idx][val_idx] = output
        n_folds_run = len(folds)

        if is_classification:
            oof_probas = np.stack(repeat_probas, axis=0)[:, all_idx]  # (R, n, C)
            oof_preds = None
        else:
            oof_probas = None
            oof_preds = np.stack(repeat_preds, axis=0)[:, all_idx]  # (R, n)
        all_y = y.iloc[all_idx]
        # Average per-repeat scores rather than scoring repeat-averaged
        # predictions: the latter measures an R-model ensemble
        # (Jensen-optimistic for convex metrics), not the single pipeline
        # refit after the search. greedy_ensemble follows the same convention.
        per_repeat_scores = _per_repeat_scores(
            metric_fn,
            all_y,
            oof_preds,
            oof_probas,
            is_classification=is_classification,
            y_train=y,
        )
        score = float(np.mean(per_repeat_scores))
        # The score before the post-processing step, to see what the step adds.
        raw = {}
        if raw_fn is not None:
            raw_scores = _per_repeat_scores(
                raw_fn,
                all_y,
                oof_preds,
                oof_probas,
                is_classification=is_classification,
                y_train=y,
            )
            raw["score_raw"] = float(np.mean(raw_scores))

        metrics = {
            "score": score,
            **raw,
            "folds_run": n_folds_run,
            "n_repeats": n_repeats,
            "runtime_s": round(time.monotonic() - start_time, 1),
        }
        if n_repeats > 1:
            metrics["score_per_repeat"] = per_repeat_scores
        if cv_meta is not None:
            metrics["server_cv_job_s"] = cv_meta["job_s"]

        _print_results(experiment_name, metric, metrics, single_fold)

        record = log_experiment(
            experiment_name,
            metrics,
            params,
            description=description,
            status="success",
            oof_indices=all_idx,
            oof_preds=oof_preds,
            oof_probas=oof_probas,
            experiment_dir=experiment_dir,
            log_path=log_path,
        )

        try:
            ensemble_result = greedy_ensemble(
                metric_fn,
                all_y,
                experiments_dir=experiments_dir,
                task=task,
                metric=metric,
                lower_is_better=lower_is_better,
                y_train=y,
                raw_metric_fn=raw_fn,
            )
        except Exception as e:
            # The experiment scored; an ensemble that fails must not turn it into
            # a failed one. Recorded, so no older ensemble stands in for this one.
            error = f"{type(e).__name__}: {e}"
            print(f"[autofit] ensemble skipped: {error}", flush=True)
            record["metrics"]["ensemble_error"] = error
            update_last_record(record, log_path=log_path)
            ensemble_result = None
        ensemble_avg_oof = None
        if ensemble_result is not None:
            ensemble_avg_oof = ensemble_result.pop("_avg_oof", None)
            record["metrics"]["score_ensemble"] = ensemble_result["score"]
            if "score_raw" in ensemble_result:
                record["metrics"]["score_ensemble_raw"] = ensemble_result["score_raw"]
            record["ensemble"] = ensemble_result
            update_last_record(record, log_path=log_path)
            _print_ensemble(metric, ensemble_result)

        _save_best_oof(
            experiments_dir,
            log_path,
            metric,
            ensemble_result,
            task,
            ensemble_avg_oof,
        )

        return record

    except _MetricSetupError:
        raise
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {experiment_name}: {error_msg}")
        traceback.print_exc()
        record = log_experiment(
            experiment_name,
            {
                "error": error_msg,
                "runtime_s": round(time.monotonic() - start_time, 1),
            },
            params,
            description=description,
            status="error",
            experiment_dir=experiment_dir,
            log_path=log_path,
        )
        return record

    finally:
        try:
            write_leaderboard(experiments_dir, lower_is_better=lower_is_better)
        except Exception as exc:
            print(f"[autofit] leaderboard update skipped: {exc}")
        try:
            _check_budget(experiments_dir, log_path)
        except BudgetExhausted as exc:
            # One line, last: an agent that reads only the tail still sees it.
            print(f"[autofit] {exc}")


def _print_results(name: str, metric: str, metrics: dict, single_fold: bool) -> None:
    if single_fold:
        folds_label = "(1 fold)"
    else:
        n_repeats = metrics.get("n_repeats", 1)
        folds_run = metrics["folds_run"]
        if n_repeats > 1:
            folds_label = f"(OOF, {folds_run} folds across {n_repeats} repeats)"
        else:
            folds_label = f"(OOF, {folds_run} folds)"
    print(f"\n{'=' * 60}")
    print(f"Experiment: {name}  {folds_label}")
    print(f"{'-' * 60}")
    print(f"  {metric:20s}  {metrics['score']:.4f}")
    if "score_raw" in metrics:
        print(f"  {'before the step':20s}  {metrics['score_raw']:.4f}")
    print(f"{'=' * 60}\n")


def _print_ensemble(metric: str, result: dict) -> None:
    print(f"{'=' * 60}")
    print(f"Greedy Ensemble ({result['size']} models)")
    print(f"{'-' * 60}")
    print(f"  {metric:20s}  {result['score']:.4f}")
    if "score_raw" in result:
        print(f"  {'before the step':20s}  {result['score_raw']:.4f}")
    for name, weight in sorted(result["weights"].items(), key=lambda kv: -kv[1]):
        print(f"    {name} w={weight:g}")
    print(f"{'=' * 60}\n")


def _save_best_oof(
    experiments_dir: str,
    log_path: str,
    metric: str,
    ensemble_result: dict | None,
    task: str,
    ensemble_avg_oof: np.ndarray | None = None,
) -> None:
    """Save OOF predictions for the current best single model and best ensemble."""
    exp_dir = Path(experiments_dir)
    log_file = Path(log_path)
    if not log_file.exists():
        return

    records = []
    for line in log_file.read_text().strip().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    successful = [r for r in records if r.get("status") == "success"]
    if not successful:
        return

    budget_path = exp_dir / "_budget.json"
    if budget_path.exists():
        budget = json.loads(budget_path.read_text())
        if "greater_is_better" in budget:
            _lower_is_better = not budget["greater_is_better"]
        else:
            _lower_is_better = metric in LOWER_IS_BETTER
    else:
        _lower_is_better = metric in LOWER_IS_BETTER

    scores = [
        r["metrics"].get("score", np.inf if _lower_is_better else -np.inf)
        for r in successful
    ]
    best_idx = int(np.argmin(scores) if _lower_is_better else np.argmax(scores))
    best_dir = Path(successful[best_idx]["dir"])

    is_regression = task == "regression"

    idx_src = best_dir / "oof_indices.npy"
    if idx_src.exists():
        shutil.copyfile(idx_src, exp_dir / "best_single_oof_indices.npy")

    # The best-single artifact is one prediction per row: the mean over the
    # experiment's per-repeat OOF stack.
    suffix = "preds" if is_regression else "probas"
    stack_src = best_dir / f"oof_{suffix}.npy"
    if stack_src.exists():
        avg_oof = np.load(stack_src).mean(axis=0)
        if is_regression:
            np.save(exp_dir / "best_single_oof_preds.npy", avg_oof)
        else:
            np.save(exp_dir / "best_single_oof_probas.npy", avg_oof)
            np.save(exp_dir / "best_single_oof_preds.npy", np.argmax(avg_oof, axis=1))

    if ensemble_result is not None and ensemble_avg_oof is not None:
        if idx_src.exists():
            shutil.copyfile(idx_src, exp_dir / "best_ensemble_oof_indices.npy")

        if is_regression:
            np.save(exp_dir / "best_ensemble_oof_preds.npy", ensemble_avg_oof)
        else:
            np.save(exp_dir / "best_ensemble_oof_probas.npy", ensemble_avg_oof)
            np.save(
                exp_dir / "best_ensemble_oof_preds.npy",
                np.argmax(ensemble_avg_oof, axis=1),
            )


def _validate_model(pipeline: Pipeline) -> None:
    """Check that the final pipeline step is an allowed model."""
    allowed_classes = allowed_model_classes()
    _, last_step = pipeline.steps[-1]
    if not isinstance(last_step, allowed_classes):
        raise ValueError(
            f"Model '{type(last_step).__name__}' is not allowed. "
            f"Use get_model() with one of: {model_names()}"
        )


def _safe_value(v: object) -> object:
    """Convert a param value to something JSON-serializable."""
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    return str(v)
