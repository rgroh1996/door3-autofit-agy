"""Custom metrics from a metric file: loading, the check on the target, the lock."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.pipeline import Pipeline

from autofit.core.autofit import Autofit
from autofit.core.evaluate import (
    _check_metric_lock,
    check_custom_metric,
    evaluate,
    file_sha256,
    load_custom_metric,
)

# Labels as strings, so a metric that got class positions would fail.
COST = """\
import numpy as np

NAME = "call_cost"
GREATER_IS_BETTER = False
DESCRIPTION = "A missed yes costs 5, a needless call 1; call above 30%."


def score(y_true, y_pred, y_proba, y_train=None):
    classes = list(np.unique(y_train))
    call = y_proba[:, classes.index("yes")] > 0.3
    yes = np.asarray(y_true) == "yes"
    return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))
"""

ABS_ERROR = """\
import numpy as np

NAME = "abs_error"
GREATER_IS_BETTER = False
DESCRIPTION = "Mean absolute error."


def score(y_true, y_pred, y_proba, y_train=None):
    return float(np.mean(np.abs(np.asarray(y_true) - y_pred)))
"""

LABELS = pd.Series(["no", "yes", "no", "no", "yes", "no"], name="churn")


def _file(tmp_path: Path, text: str, name: str = "metric.py") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test__load_custom_metric__metric_file__its_name_direction_and_score(
    tmp_path: Path,
) -> None:
    metric = load_custom_metric(_file(tmp_path, COST))

    assert metric.name == "call_cost" and metric.greater_is_better is False
    assert metric.description.startswith("A missed yes costs 5")
    proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert metric.fn(pd.Series(["yes", "yes"]), None, proba, y_train=LABELS) == 2.5


def test__load_custom_metric__parts_missing__each_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as e:
        load_custom_metric(_file(tmp_path, "GREATER_IS_BETTER = 1\n"))

    for part in ("NAME", "GREATER_IS_BETTER", "DESCRIPTION", "score("):
        assert part in str(e.value)


def test__load_custom_metric__output_type__read_or_none(tmp_path: Path) -> None:
    declared = _file(tmp_path, ABS_ERROR + 'OUTPUT_TYPE = "median"\n', "a.py")

    assert load_custom_metric(declared).output_type == "median"
    assert load_custom_metric(_file(tmp_path, ABS_ERROR, "b.py")).output_type is None


def test__load_custom_metric__output_type_not_mean_or_median__refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="OUTPUT_TYPE must be one of"):
        load_custom_metric(_file(tmp_path, ABS_ERROR + 'OUTPUT_TYPE = "mode"\n'))


def test__check_custom_metric__output_type_on_classification__refused(
    tmp_path: Path,
) -> None:
    metric = load_custom_metric(_file(tmp_path, COST + 'OUTPUT_TYPE = "median"\n'))

    with pytest.raises(ValueError, match="OUTPUT_TYPE is for regression"):
        check_custom_metric(metric, LABELS, "classification")


def test__load_custom_metric__a_built_in_name__refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'rmse' is a built-in metric's name"):
        load_custom_metric(_file(tmp_path, ABS_ERROR.replace("abs_error", "rmse")))


def test__load_custom_metric__fails_on_import__the_error_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="failed to load: ModuleNotFoundError"):
        load_custom_metric(_file(tmp_path, "import not_a_module\n"))


def test__check_custom_metric__classification__perfect_then_constant(
    tmp_path: Path,
) -> None:
    metric = load_custom_metric(_file(tmp_path, COST))

    perfect, constant = check_custom_metric(metric, LABELS, "classification")

    # The class shares (2 of 6 "yes") call everyone: 4 needless calls of 6.
    assert perfect == 0 and constant == pytest.approx(4 / 6)


def test__check_custom_metric__regression__perfect_then_the_mean(
    tmp_path: Path,
) -> None:
    metric = load_custom_metric(_file(tmp_path, ABS_ERROR))

    scores = check_custom_metric(metric, pd.Series([1.0, 2.0, 6.0]), "regression")

    assert scores == (0.0, pytest.approx(2.0))


def test__check_custom_metric__flipped_direction__refused(tmp_path: Path) -> None:
    text = COST.replace("GREATER_IS_BETTER = False", "GREATER_IS_BETTER = True")
    metric = load_custom_metric(_file(tmp_path, text))

    with pytest.raises(ValueError, match="perfect ones must score higher"):
        check_custom_metric(metric, LABELS, "classification")


@pytest.mark.parametrize(
    ("body", "message"),
    [("return float('nan')", "not a finite number"), ("return 1 / 0", "failed")],
)
def test__check_custom_metric__no_number__refused(
    tmp_path: Path, body: str, message: str
) -> None:
    text = ABS_ERROR.replace(
        "return float(np.mean(np.abs(np.asarray(y_true) - y_pred)))", body
    )
    metric = load_custom_metric(_file(tmp_path, text))

    with pytest.raises(ValueError, match=message):
        check_custom_metric(metric, pd.Series([1.0, 2.0]), "regression")


def _locked(tmp_path: Path) -> tuple[Path, Path]:
    """A session dir whose budget locks the metric file next to it."""
    session = tmp_path / "experiments_a"
    session.mkdir()
    path = _file(tmp_path, COST, "custom_metric.py")
    budget = {
        "max_iterations": 20,
        "metric": "call_cost",
        "greater_is_better": False,
        "metric_file": path.name,
        "metric_sha256": file_sha256(path),
    }
    (session / "_budget.json").write_text(json.dumps(budget))
    return session, path


def test__check_metric_lock__the_session_metric__passes(tmp_path: Path) -> None:
    session, path = _locked(tmp_path)

    _check_metric_lock(str(session), "call_cost", str(path))


def test__check_metric_lock__changed_file__refused(tmp_path: Path) -> None:
    session, path = _locked(tmp_path)
    path.write_text(COST.replace("5 *", "50 *"))

    with pytest.raises(ValueError, match="metric is locked"):
        _check_metric_lock(str(session), "call_cost", str(path))


@pytest.mark.parametrize(
    ("metric", "with_path"), [("roc_auc", False), ("call_cost", False), ("x", True)]
)
def test__check_metric_lock__other_metric_or_no_file__refused(
    tmp_path: Path, metric: str, with_path: bool
) -> None:
    session, path = _locked(tmp_path)

    with pytest.raises(ValueError, match="metric is locked"):
        _check_metric_lock(str(session), metric, str(path) if with_path else None)


def test__check_metric_lock__built_in_session_and_a_metric_file__refused(
    tmp_path: Path,
) -> None:
    (tmp_path / "_budget.json").write_text(json.dumps({"metric": "roc_auc"}))

    _check_metric_lock(str(tmp_path), "roc_auc", None)
    with pytest.raises(ValueError, match="metric is locked"):
        _check_metric_lock(str(tmp_path), "roc_auc", str(_file(tmp_path, COST)))


def test__check_session_metric__continue_with_another_metric__refused(
    tmp_path: Path,
) -> None:
    session, path = _locked(tmp_path)
    budget = json.loads((session / "_budget.json").read_text())

    Autofit()._check_session_metric(str(session), budget)
    Autofit(metric_file=str(path))._check_session_metric(str(session), budget)
    with pytest.raises(ValueError, match="scores with 'call_cost', not 'roc_auc'"):
        Autofit(metric="roc_auc")._check_session_metric(str(session), budget)
    changed = _file(tmp_path, COST.replace("5 *", "50 *"), "changed.py")
    with pytest.raises(ValueError, match="a changed metric needs a new session"):
        Autofit(metric_file=str(changed))._check_session_metric(str(session), budget)


def test__resolve_metric_config__metric_file_and_another_metric__refused(
    tmp_path: Path,
) -> None:
    af = Autofit(metric="roc_auc", metric_file=str(_file(tmp_path, COST)))

    with pytest.raises(ValueError, match="give the file alone"):
        af._resolve_metric_config(LABELS)


def test__load_and_retrain__custom_lower_is_better__best_by_the_budget(
    tmp_path: Path,
) -> None:
    session, _ = _locked(tmp_path)
    for name, strategy in (("001_baseline", "most_frequent"), ("002_x", "prior")):
        (session / name).mkdir()
        with open(session / name / "pipeline.pkl", "wb") as f:
            cloudpickle.dump(
                Pipeline([("model", DummyClassifier(strategy=strategy))]), f
            )
    records = [
        {
            "name": "baseline",
            "status": "success",
            "dir": str(session / "001_baseline"),
            "metrics": {"score": 0.9},
        },
        {
            "name": "x",
            "status": "success",
            "dir": str(session / "002_x"),
            "metrics": {"score": 0.4},
        },
    ]
    (session / "experiments.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    af = Autofit(task="classification")
    af.metric_ = "call_cost"

    af._load_and_retrain(session, pd.DataFrame({"a": [1.0, 2.0, 3.0]}), LABELS[:3])

    assert af.best_pipeline_.named_steps["model"].strategy == "prior"


def test__session_metric__file_changed_since_the_start__refused(tmp_path: Path) -> None:
    from autofit.core.evaluate import session_metric
    from autofit.core.report_facts import _metric_source

    session, path = _locked(tmp_path)
    budget = json.loads((session / "_budget.json").read_text())
    assert session_metric(session) == ("call_cost", str(path))
    assert _metric_source(budget, session) == COST

    path.write_text(COST.replace("5 *", "50 *"))

    with pytest.raises(ValueError, match="changed since the session started"):
        session_metric(session)
    assert _metric_source(budget, session) is None


def test__resolve_metric_config__metric_file_not_py__refused(tmp_path: Path) -> None:
    af = Autofit(metric_file=str(_file(tmp_path, COST, "metric.txt")))

    with pytest.raises(ValueError, match="is not a .py file"):
        af._resolve_metric_config(LABELS)


def test__load_custom_metric__dataclass_in_the_file__loads(tmp_path: Path) -> None:
    text = (
        "from __future__ import annotations\n\n"
        "from dataclasses import dataclass\n\n\n"
        "@dataclass\nclass Cost:\n    miss: float = 5.0\n\n\n"
    ) + ABS_ERROR

    assert load_custom_metric(_file(tmp_path, text)).name == "abs_error"


def test__load_custom_metric__exits_on_import__load_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="failed to load: SystemExit"):
        load_custom_metric(_file(tmp_path, "import sys\nsys.exit(2)\n"))


def test__check_custom_metric__missing_target_values__scored_without_them(
    tmp_path: Path,
) -> None:
    metric = load_custom_metric(_file(tmp_path, ABS_ERROR))

    scores = check_custom_metric(metric, pd.Series([1.0, None, 2.0, 6.0]), "regression")

    assert scores == (0.0, pytest.approx(2.0))


WEIGHTED_MAE = """\
import numpy as np

NAME = "weighted_mae"
GREATER_IS_BETTER = False
DESCRIPTION = "Mean absolute error weighted by exposure."
SAMPLE_WEIGHT_COLUMN = "exposure"


def score(y_true, y_pred, y_proba, sample_weight=None):
    return np.average(np.abs(np.asarray(y_true) - y_pred), weights=sample_weight)
"""


def test__check_custom_metric__weights_follow_labeled_rows(tmp_path: Path) -> None:
    metric = load_custom_metric(_file(tmp_path, WEIGHTED_MAE))
    y = pd.Series([1.0, None, 2.0, 6.0])
    X = pd.DataFrame({"exposure": [1, 100, 2, 3]})

    scores = check_custom_metric(metric, y, "regression", X=X)

    assert scores == (0.0, pytest.approx((2 + 2 + 9) / 6))


def test__resolve_metric_config__missing_weight_column__refused(tmp_path: Path) -> None:
    af = Autofit(task="regression", metric_file=str(_file(tmp_path, WEIGHTED_MAE)))

    with pytest.raises(ValueError, match="exposure"):
        af._resolve_metric_config(pd.Series([1.0, 2.0]), X=pd.DataFrame({"a": [1, 2]}))


@pytest.mark.parametrize("column", ["", "Fold", 1])
def test__load_custom_metric__invalid_weight_column__refused(
    tmp_path: Path, column: str | int
) -> None:
    with pytest.raises(ValueError, match="SAMPLE_WEIGHT_COLUMN"):
        load_custom_metric(
            _file(tmp_path, WEIGHTED_MAE.replace('"exposure"', repr(column)))
        )


@pytest.mark.parametrize("weights", [[1, "bad"], [1, np.inf], [1, -2], [0, 0]])
def test__check_custom_metric__invalid_weights__names_column(
    tmp_path: Path, weights: list
) -> None:
    metric = load_custom_metric(_file(tmp_path, WEIGHTED_MAE))
    with pytest.raises(ValueError, match="exposure"):
        check_custom_metric(
            metric,
            pd.Series([1, 2]),
            "regression",
            X=pd.DataFrame({"exposure": weights}),
        )


def test__evaluate__unknown_metric__fails_before_logging_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("autofit.core.evaluate")
    monkeypatch.setattr(module, "allowed_model_classes", lambda: (DummyRegressor,))
    experiment = tmp_path / "baseline"
    experiment.mkdir()
    with pytest.raises(ValueError, match="Unknown metric"):
        evaluate(
            Pipeline([("model", DummyRegressor())]),
            X=pd.DataFrame({"a": range(10)}),
            y=pd.Series(range(10)),
            task="regression",
            metric="unknown",
            experiment_name="baseline",
            experiment_dir=str(experiment),
        )
    assert not (tmp_path / "experiments.jsonl").exists()


def test__evaluate__missing_second_target__folds_and_weights_stay_aligned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("autofit.core.evaluate")
    monkeypatch.setattr(module, "allowed_model_classes", lambda: (DummyRegressor,))
    metric = _file(tmp_path, WEIGHTED_MAE.replace("np.asarray(y_true)", 'y_true["y"]'))
    X = pd.DataFrame({"fold": [-1, 0, 0, -1, 0], "exposure": [8, 1, 9, 7, 3]})
    y = pd.DataFrame({"y": [0, 1, 2, 0, 5], "other": [1, 1, None, 1, 1]})
    experiment = tmp_path / "baseline"
    experiment.mkdir()

    record = evaluate(
        Pipeline([("model", DummyRegressor())]),
        X=X,
        y=y,
        task="regression",
        metric="weighted_mae",
        custom_metric_path=str(metric),
        experiment_name="baseline",
        experiment_dir=str(experiment),
    )

    assert record["metrics"]["score"] == pytest.approx((1 + 3 * 5) / 4)
