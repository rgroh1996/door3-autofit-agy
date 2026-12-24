"""Lightweight metric metadata shared across modules without heavy deps."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

from autofit.records import LOWER_IS_BETTER

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "DISPLAY_NAMES",
    "LOWER_IS_BETTER",
    "OUTPUT_TYPES",
    "REGRESSION_OUTPUT_TYPE",
    "display_name",
    "regression_output_type",
]

# Point-estimate aggregation of the predictive distribution per regression
# metric: MAE is minimized by the conditional median, RMSE and R2 by the mean.
# A custom metric's file may declare its own (`OUTPUT_TYPE`); otherwise the mean.
REGRESSION_OUTPUT_TYPE = {
    "rmse": "mean",
    "mae": "median",
    "r2": "mean",
    "qwk": "mean",
}

# The aggregations an experiment or a metric file can choose. TabPFN also
# predicts the mode and quantiles, which no metric here is minimized by.
OUTPUT_TYPES = ("mean", "median")


# Metric ids as people say them (the sidebar's METRIC_NAMES says the same).
DISPLAY_NAMES = {
    "accuracy": "accuracy",
    "f1_macro": "F1 (macro)",
    "log_loss": "log loss",
    "roc_auc": "ROC AUC",
    "roc_auc_ovr": "ROC AUC (one vs rest)",
    "average_precision": "average precision",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
    "qwk": "QWK",
}


def display_name(metric: str) -> str:
    """A metric's name as people say it; a custom metric keeps its own name."""
    return DISPLAY_NAMES.get(metric, metric)


def regression_output_type(
    model: object, metric: str, metric_file_default: str | None = None
) -> str:
    """The aggregation (mean/median) a regressor predicts with.

    The model's own `output_type` (an experiment's choice), else the metric
    file's `OUTPUT_TYPE`, else the built-in metric's, else the mean.
    """
    own = getattr(model, "output_type", None)
    if own is not None and own not in OUTPUT_TYPES:
        raise ValueError(
            f"output_type must be one of {list(OUTPUT_TYPES)} or left out; got {own!r}"
        )
    return own or metric_file_default or REGRESSION_OUTPUT_TYPE.get(metric, "mean")


def _metric_accepts_y_train(fn: Callable) -> bool:
    """Check whether a metric function accepts a y_train keyword argument."""
    try:
        sig = inspect.signature(fn)
        return "y_train" in sig.parameters
    except (ValueError, TypeError):
        return False


def _call_metric(
    fn: Callable,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None,
    *,
    y_train: ArrayLike | None = None,
) -> float:
    """Call a metric function, passing y_train only if it accepts it."""
    if y_train is not None and _metric_accepts_y_train(fn):
        return fn(y_true, y_pred, y_proba, y_train=y_train)
    return fn(y_true, y_pred, y_proba)
