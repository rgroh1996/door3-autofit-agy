"""Tests for autofit.core.metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from autofit.core.metrics import regression_output_type


@pytest.mark.parametrize(
    ("own", "metric", "file_default", "expected"),
    [
        (None, "mae", None, "median"),
        (None, "rmse", None, "mean"),
        (None, "r2", None, "mean"),
        (None, "custom_metric", None, "mean"),
        (None, "custom_metric", "median", "median"),
        ("mean", "mae", None, "mean"),
        ("median", "rmse", None, "median"),
        ("mean", "custom_metric", "median", "mean"),
    ],
)
def test__regression_output_type__model_then_file_then_metric(
    own: str | None, metric: str, file_default: str | None, expected: str
) -> None:
    model = SimpleNamespace(output_type=own)
    assert regression_output_type(model, metric, file_default) == expected


def test__regression_output_type__model_without_the_parameter__metric_default() -> None:
    assert regression_output_type(object(), "mae") == "median"


@pytest.mark.parametrize("value", ["mode", "quantiles", "MEDIAN"])
def test__regression_output_type__not_mean_or_median__refused(value: str) -> None:
    with pytest.raises(ValueError, match="output_type must be one of"):
        regression_output_type(SimpleNamespace(output_type=value), "rmse")
