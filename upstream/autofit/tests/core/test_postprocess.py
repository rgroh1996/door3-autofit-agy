"""Post-processing fit on out-of-fold predictions: QWK, cut points, temperature."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.pipeline import Pipeline

from autofit.core.autofit import Autofit
from autofit.core.evaluate import (
    check_custom_metric,
    evaluate,
    load_custom_metric,
    session_scorer,
)
from autofit.core.postprocess import (
    BUILT_IN,
    check_postprocess,
    fit_cut_points,
    fit_temperature,
    qwk,
    with_postprocess,
)

evaluate_mod = importlib.import_module("autofit.core.evaluate")


def _grades(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Grades 1 to 5 and a noisy score that squeezes them toward the middle."""
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 6, n)
    pred = 3 + 0.4 * (y - 3) + rng.normal(0, 0.3, n)
    return y, pred


def test__qwk__labels__as_sklearn_with_the_training_grades() -> None:
    rng = np.random.default_rng(1)
    y, pred = rng.integers(1, 9, 300), rng.integers(1, 9, 300)
    train = np.arange(1, 9)

    assert qwk(y, pred, None, y_train=train) == pytest.approx(
        cohen_kappa_score(y, pred, weights="quadratic", labels=train)
    )


def test__qwk__values_between_grades__the_nearest_grade_scored() -> None:
    y = np.array([1, 2, 3, 4])

    assert qwk(y, np.array([1.2, 2.4, 2.6, 4.9]), None, y_train=y) == pytest.approx(
        cohen_kappa_score(y, [1, 2, 3, 4], weights="quadratic")
    )


def test__qwk__not_whole_numbers__refused() -> None:
    with pytest.raises(ValueError, match="whole-number grades"):
        qwk(np.array([1.5, 2.0]), np.array([1.0, 2.0]))


def test__fit_cut_points__squeezed_scores__every_grade_recovered() -> None:
    y = np.repeat([1, 2, 3, 4], 25)
    pred = 2.5 + 0.1 * (y - 2.5)  # rounding puts every row on grade 2 or 3

    step = BUILT_IN["cut_points"]
    graded, _ = step.transform(step.fit(y, pred, None, y_train=y), pred, None)

    assert graded.tolist() == y.tolist() and graded.dtype == np.int64
    assert qwk(y, pred, None, y_train=y) < 0.8


def test__fit_cut_points__noisy_scores__beats_rounding_and_kappa_is_sklearns() -> None:
    y, pred = _grades()
    classes = np.arange(1, 6)

    cuts = fit_cut_points(pred, y.astype(float), classes.astype(float))
    graded = classes[np.searchsorted(cuts, pred, side="right")]

    tuned = cohen_kappa_score(y, graded, weights="quadratic", labels=classes)
    assert tuned > qwk(y, pred, None, y_train=y) + 0.05
    assert np.all(np.diff(cuts) >= 0)
    # Each cut point sits where moving it alone does not help.
    for j in range(len(cuts)):
        for shift in (-0.05, 0.05):
            moved = cuts.copy()
            moved[j] += shift
            other = classes[np.searchsorted(np.sort(moved), pred, side="right")]
            assert tuned >= cohen_kappa_score(y, other, weights="quadratic") - 1e-12


def test__fit_temperature__overconfident_chances__softened_and_log_loss_lower() -> None:
    rng = np.random.default_rng(2)
    truth = rng.integers(0, 3, 600)
    logits = rng.normal(0, 1, (600, 3))
    logits[np.arange(600), truth] += 1.0
    sure = np.exp(4 * logits) / np.exp(4 * logits).sum(axis=1, keepdims=True)

    step = BUILT_IN["temperature"]
    state = step.fit(truth, sure.argmax(axis=1), sure, y_train=truth)
    labels, tempered = step.transform(state, sure.argmax(axis=1), sure)

    assert state["scale"] < 1
    assert log_loss(truth, tempered) < log_loss(truth, sure)
    assert labels.tolist() == sure.argmax(axis=1).tolist()
    assert fit_temperature(tempered, truth) == pytest.approx(1.0, abs=1e-3)


def test__with_postprocess__cut_points__the_metric_scores_the_tuned_grades() -> None:
    y, pred = _grades()

    scored = with_postprocess(qwk, BUILT_IN["cut_points"])(y, pred, None, y_train=y)

    step = BUILT_IN["cut_points"]
    graded, _ = step.transform(step.fit(y, pred, None, y_train=y), pred, None)
    assert scored == pytest.approx(cohen_kappa_score(y, graded, weights="quadratic"))
    assert scored > qwk(y, pred, None, y_train=y)


@pytest.mark.parametrize(
    ("name", "metric", "task", "message"),
    [
        ("round", "qwk", "regression", "unknown postprocess 'round'"),
        ("cut_points", "rmse", "regression", "tunes qwk, not rmse"),
        ("temperature", "log_loss", "regression", "works on classification"),
    ],
)
def test__check_postprocess__does_not_fit__refused(
    name: str, metric: str, task: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_postprocess(name, metric, task)


# ---------------------------------------------------------------------------
# evaluate(): every score through the step
# ---------------------------------------------------------------------------


class _Squeezed(RegressorMixin, BaseEstimator):
    """Predicts the column `a`, squeezed toward 3 (mirrored for `flip`)."""

    def __init__(self, flip: bool = False, squeeze: float = 0.1) -> None:
        self.flip = flip
        self.squeeze = squeeze

    def fit(self, X: pd.DataFrame, y: pd.Series) -> _Squeezed:
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame, output_type: str = "mean") -> np.ndarray:
        a = np.asarray(X["a"], dtype=float)
        return 3 + self.squeeze * (a - 3) * (-1 if self.flip else 1)


def _graded_frame(n: int = 80) -> tuple[pd.DataFrame, pd.Series]:
    y = pd.Series(np.tile([1, 2, 3, 4, 5], n // 5), name="target")
    return pd.DataFrame({"a": y.to_numpy(dtype=float)}), y


def _evaluate(
    session: Path, name: str, postprocess: str | None, flip: bool = False
) -> dict:
    X, y = _graded_frame()
    exp_dir = session / name
    exp_dir.mkdir(parents=True)
    return evaluate(
        Pipeline([("model", _Squeezed(flip=flip))]),
        X=X,
        y=y,
        task="regression",
        metric="qwk",
        postprocess=postprocess,
        experiment_name=name,
        experiment_dir=str(exp_dir),
        n_splits=4,
    )


@pytest.fixture
def squeezed_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate_mod, "allowed_model_classes", lambda: (_Squeezed,))


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__cut_points__scores_the_tuned_grades_rounding_does_not(
    tmp_path: Path,
) -> None:
    tuned = _evaluate(tmp_path / "experiments_a", "001_tuned", "cut_points")
    rounded = _evaluate(tmp_path / "experiments_b", "001_rounded", None)

    assert tuned["metrics"]["score"] == pytest.approx(1.0)
    assert rounded["metrics"]["score"] < 0.8
    # The score before the step: what rounding gets; none without a step.
    assert tuned["metrics"]["score_raw"] == rounded["metrics"]["score"]
    assert "score_raw" not in rounded["metrics"]


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__cut_points__ensemble_picks_blends_after_the_step(
    tmp_path: Path,
) -> None:
    session = tmp_path / "experiments_a"
    _evaluate(session, "001_up", "cut_points")
    record = _evaluate(session, "002_down", "cut_points", flip=True)

    # Cut points rise with the predictions, so the flipped model grades no
    # better than chance; blended, the two cancel out. The ensemble keeps the
    # first alone, at the score only its tuned grades reach (rounded: below 0.8).
    assert record["metrics"]["score"] <= 0
    assert record["metrics"]["score_ensemble"] == pytest.approx(1.0)
    assert record["ensemble"]["weights"] == {"001_up": 1.0}
    assert record["metrics"]["score_ensemble_raw"] < 0.8  # rounded, as above


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__postprocess_other_than_the_session_s__refused(
    tmp_path: Path,
) -> None:
    session = tmp_path / "experiments_a"
    session.mkdir()
    budget = {"max_iterations": 9, "metric": "qwk", "postprocess": "cut_points"}
    (session / "_budget.json").write_text(json.dumps(budget))

    with pytest.raises(ValueError, match="postprocess='cut_points'"):
        _evaluate(session, "002_rounded", None)


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__postprocess_for_another_metric__refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tunes log_loss, not qwk"):
        _evaluate(tmp_path, "001_x", "temperature")


# ---------------------------------------------------------------------------
# A metric file's own step
# ---------------------------------------------------------------------------

THRESHOLD = """\
import numpy as np

NAME = "call_cost"
GREATER_IS_BETTER = False
DESCRIPTION = "A missed yes costs 5, a needless call 1; calls in y_pred."


def score(y_true, y_pred, y_proba, y_train=None):
    yes = np.asarray(y_true) == "yes"
    call = np.asarray(y_pred) == "yes"
    return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))


def fit(y_true, y_pred, y_proba, y_train=None):
    yes = np.asarray(y_true) == "yes"
    def cost(t):
        call = y_proba[:, 1] > t
        return np.mean(5 * (yes & ~call) + 1 * (~yes & call))
    return float(min(np.linspace(0.02, 0.98, 49), key=cost))


def transform(state, y_pred, y_proba):
    return np.where(y_proba[:, 1] > state, "yes", "no"), y_proba
"""

LABELS = pd.Series(["no", "yes", "no", "no", "yes", "no"] * 5, name="churn")


def test__metric_file__fit_and_transform__scores_after_its_threshold(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metric.py"
    path.write_text(THRESHOLD)
    fn, lower, raw = session_scorer("call_cost", str(path), None)
    # A timid model: a "yes" never gets above 0.5, so argmax calls no one.
    proba_yes = np.where(LABELS == "yes", 0.4, 0.1)
    proba = np.column_stack([1 - proba_yes, proba_yes])
    argmax = np.where(proba_yes > 0.5, "yes", "no")

    assert lower and raw is not None
    assert raw(LABELS, argmax, proba) == pytest.approx(5 / 3)  # before the step
    assert fn(LABELS, argmax, proba, y_train=LABELS) == 0.0
    assert load_custom_metric(path).fn(LABELS, argmax, proba) == pytest.approx(5 / 3)
    check_custom_metric(load_custom_metric(path), LABELS, "classification")


def test__metric_file__fit_without_transform__refused(tmp_path: Path) -> None:
    path = tmp_path / "metric.py"
    path.write_text(THRESHOLD.split("def transform")[0])

    with pytest.raises(ValueError, match="needs both fit"):
        load_custom_metric(path)


def test__metric_file__step_too_slow__refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "metric.py"
    path.write_text(THRESHOLD)
    monkeypatch.setattr(evaluate_mod, "POSTPROCESS_SECONDS", 0.0)

    with pytest.raises(ValueError, match="must take under 0s"):
        check_custom_metric(load_custom_metric(path), LABELS, "classification")


def test__metric_file__step_and_postprocess__refused(tmp_path: Path) -> None:
    path = tmp_path / "metric.py"
    path.write_text(THRESHOLD)

    with pytest.raises(ValueError, match="its own fit and transform"):
        session_scorer("call_cost", str(path), "temperature")


# ---------------------------------------------------------------------------
# The final model
# ---------------------------------------------------------------------------


def _graded_session(
    tmp_path: Path, repeats: int = 1, rows: np.ndarray | None = None
) -> tuple[Path, pd.DataFrame, pd.Series]:
    """A session whose only experiment predicts squeezed grades, as evaluate() saves.

    `rows`: the rows the folds covered (default all, in order); `repeats`: the
    stack's repeats.
    """
    work = tmp_path / "work"
    session = work / "experiments_a"
    exp = session / "001_baseline"
    exp.mkdir(parents=True)
    X, y = _graded_frame()
    X.assign(target=y).to_csv(work / "train.csv", index=False)
    pipeline = Pipeline([("model", _Squeezed())])
    with open(exp / "pipeline.pkl", "wb") as f:
        cloudpickle.dump(pipeline, f)
    rows = np.arange(len(y)) if rows is None else rows
    np.save(exp / "oof_indices.npy", rows)
    oof = _Squeezed().predict(X.iloc[rows])
    np.save(exp / "oof_preds.npy", np.stack([oof] * repeats))
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(exp),
        "metrics": {"score": 1.0},
    }
    (exp / "result.json").write_text(json.dumps(record))
    (session / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    budget = {"max_iterations": 1, "metric": "qwk", "postprocess": "cut_points"}
    (session / "_budget.json").write_text(json.dumps(budget))
    return session, X, y


def test__load_and_retrain__cut_points__predict_gives_the_grades(
    tmp_path: Path,
) -> None:
    session, X, y = _graded_session(tmp_path)
    af = Autofit(task="regression", metric="qwk", postprocess="cut_points")
    af.metric_ = "qwk"
    X_prep, y_prep, af.train_target_ = af._prepare_data(X, y)

    af._load_and_retrain(session, X_prep, y_prep)

    assert af.predict(X).tolist() == y.tolist()
    final = json.loads((session / "final_model.json").read_text())
    assert final["postprocess"]["name"] == "cut_points"
    assert len(final["postprocess"]["state"]["cut_points"]) == 4


@pytest.mark.parametrize("ensemble", [False, True])
def test__experiment_model__cut_points__fit_on_the_experiment_s_own_predictions(
    tmp_path: Path, ensemble: bool
) -> None:
    from autofit.core.evaluate import fit_final_postprocess

    session, X, y = _graded_session(tmp_path)
    exp = session / "002_plain"
    exp.mkdir()
    with open(exp / "pipeline.pkl", "wb") as f:
        cloudpickle.dump(Pipeline([("model", _Squeezed(squeeze=1.0))]), f)
    np.save(exp / "oof_indices.npy", np.arange(len(y)))
    np.save(exp / "oof_preds.npy", X["a"].to_numpy()[None, :])
    record = {"name": "plain", "status": "success", "dir": str(exp)}
    if ensemble:
        record["ensemble"] = {"weights": {"001_baseline": 0.5, "002_plain": 0.5}}
    with open(session / "experiments.jsonl", "a") as f:
        f.write(json.dumps(record | {"metrics": {"score": 2.0}}) + "\n")
    af = Autofit(task="regression", metric="qwk", postprocess="cut_points")
    af.metric_, af.session_dir_ = "qwk", str(session)
    X_prep, y_prep, af.train_target_ = af._prepare_data(X, y)
    af._load_and_retrain(session, X_prep, y_prep)

    if ensemble:
        assert len(af.ensemble_pipelines_) == 2
        base = af.experiment_model("001_baseline")
    else:
        assert "001_baseline" not in af.fitted_pipelines_
        base = af.experiment_model("001_baseline", X, y)

    own = fit_final_postprocess(
        session,
        {"001_baseline": 1},
        step=BUILT_IN["cut_points"],
        data_path=str(session.parent / "train.csv"),
        target="target",
        task="regression",
    )
    assert base.postprocess_state_ == own != af.postprocess_state_
    assert base.predict(X).tolist() == y.tolist() == af.predict(X).tolist()


def test__qwk__a_true_grade_the_training_target_lacks__refused() -> None:
    with pytest.raises(ValueError, match=r"true values \[6.0\] are not among"):
        qwk(np.array([1, 6]), np.array([1, 2]), None, y_train=np.array([1, 2, 3]))


def test__fit__qwk_with_the_default_classification_task__refused(
    tmp_path: Path,
) -> None:
    X, y = _graded_frame()

    with pytest.raises(ValueError, match="pass task='regression'"):
        Autofit(metric="qwk", working_dir=str(tmp_path)).fit(X, y)


@pytest.mark.usefixtures("squeezed_allowed")
def test__compute_session_ensemble__cut_points__blends_scored_after_the_step(
    tmp_path: Path,
) -> None:
    from autofit.core.evaluate import compute_session_ensemble

    session = tmp_path / "experiments_a"
    _evaluate(session, "001_up", "cut_points")
    _evaluate(session, "002_down", "cut_points", flip=True)
    X, y = _graded_frame()
    X.assign(target=y).to_csv(tmp_path / "train.csv", index=False)
    budget = {"max_iterations": 9, "metric": "qwk", "postprocess": "cut_points"}
    (session / "_budget.json").write_text(json.dumps(budget))

    result = compute_session_ensemble(
        str(session),
        data_path=str(tmp_path / "train.csv"),
        target="target",
        task="regression",
        metric="qwk",
    )

    assert result["score"] == pytest.approx(1.0)


FAILS_ON_BLENDS = """\
import numpy as np

NAME = "abs_grade_error"
GREATER_IS_BETTER = False
DESCRIPTION = "Mean absolute error after rounding."
CALLS = []


def score(y_true, y_pred, y_proba, y_train=None):
    return float(np.mean(np.abs(np.asarray(y_true) - y_pred)))


def fit(y_true, y_pred, y_proba, y_train=None):
    CALLS.append(1)
    if len(CALLS) > 1:  # the experiment's own score is the first call
        raise RuntimeError("no blends")
    return None


def transform(state, y_pred, y_proba):
    return np.round(y_pred), y_proba
"""


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__post_processing_fails_on_a_blend__experiment_still_scored(
    tmp_path: Path,
) -> None:
    metric = tmp_path / "metric.py"
    metric.write_text(FAILS_ON_BLENDS)
    X, y = _graded_frame()
    session = tmp_path / "experiments_a"
    records = []
    for name in ("001_up", "002_down"):
        (session / name).mkdir(parents=True)
        records.append(
            evaluate(
                Pipeline([("model", _Squeezed(flip=name == "002_down"))]),
                X=X,
                y=y,
                task="regression",
                metric="abs_grade_error",
                custom_metric_path=str(metric),
                experiment_name=name,
                experiment_dir=str(session / name),
                n_splits=4,
            )
        )

    assert records[1]["status"] == "success"
    assert "score_ensemble" not in records[1]["metrics"]


class _Probas(BaseEstimator):
    """Classifier stand-in: the chance of the second class is the column `p`."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.asarray(X["p"], dtype=float)
        return np.column_stack([1 - p, p])


def test__predict__step_sees_train_csv_labels_and_caller_gets_their_own() -> None:
    from autofit.core.postprocess import PostProcess

    seen: list[list] = []

    def transform(
        state: float, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        seen.append(y_pred.tolist())
        return np.where(y_proba[:, 1] > state, 10, 2), y_proba

    af = Autofit(task="classification")
    af.use_ensemble = False
    af._fit_dtypes_ = {"p": np.dtype("float64")}
    af._fit_allnull_columns_ = []
    af.best_pipeline_ = Pipeline([("model", _Probas())])
    af.classes_ = np.array(["2", "10"], dtype=object)  # the caller's labels
    af.canonical_classes_ = np.array([2, 10])  # train.csv's, as fit saw them
    af.postprocess_step_ = PostProcess("threshold", None, transform)
    af.postprocess_state_ = 0.2

    labels = af.predict(pd.DataFrame({"p": [0.1, 0.3, 0.9]}))

    assert seen == [[2, 2, 10]]
    assert labels.tolist() == ["2", "10", "10"]


@pytest.mark.parametrize("metric", ["f1_macro", "accuracy"])
def test__fit_threshold__the_best_cut_as_brute_force_over_every_cut(
    metric: str,
) -> None:
    from sklearn.metrics import accuracy_score, f1_score

    from autofit.core.postprocess import fit_threshold

    rng = np.random.default_rng(3)
    yes = rng.random(300) < 0.3
    score = np.round(np.clip(0.2 + 0.25 * yes + rng.normal(0, 0.15, 300), 0, 1), 2)

    cut = fit_threshold(score, yes, metric)

    def value(t: float) -> float:
        called = score > t
        if metric == "accuracy":
            return accuracy_score(yes, called)
        return f1_score(yes, called, average="macro")

    values = np.unique(score)
    cuts = [values[0] - 1, *((values[:-1] + values[1:]) / 2), values[-1]]
    assert value(cut) == pytest.approx(max(value(t) for t in cuts))
    assert value(cut) > value(0.5)


class _Timid(BaseEstimator):
    """Classifier stand-in: a "yes" row gets 0.3, a "no" row 0.1; argmax says no."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> _Timid:
        self.fitted_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 0.1 + 0.2 * np.asarray(X["a"], dtype=float)
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize(
    ("postprocess", "perfect"), [("threshold", True), (None, False)]
)
def test__evaluate__threshold__f1_after_the_tuned_cut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    postprocess: str | None,
    perfect: bool,
) -> None:
    monkeypatch.setattr(evaluate_mod, "allowed_model_classes", lambda: (_Timid,))
    y = pd.Series(["no", "no", "no", "yes"] * 20, name="target")
    X = pd.DataFrame({"a": (y == "yes").astype(float)})
    (tmp_path / "001_x").mkdir()

    record = evaluate(
        Pipeline([("model", _Timid())]),
        X=X,
        y=y,
        task="classification",
        metric="f1_macro",
        postprocess=postprocess,
        experiment_name="x",
        experiment_dir=str(tmp_path / "001_x"),
        n_splits=4,
    )

    assert (record["metrics"]["score"] == pytest.approx(1.0)) is perfect


def test__threshold__three_classes__refused() -> None:
    with pytest.raises(ValueError, match="needs 2 classes, and the target has 3"):
        check_postprocess("threshold", "f1_macro", "classification", 3)
    proba = np.full((3, 3), 1 / 3)
    with pytest.raises(ValueError, match="calls one of two classes"):
        BUILT_IN["threshold"].fit(np.array([0, 1, 2]), None, proba)


# Labels scored by a cost, lower is better: the threshold step tunes it as a
# black box, since it is no counted metric.
LABEL_COST = """\
import numpy as np

NAME = "call_cost"
GREATER_IS_BETTER = False
DESCRIPTION = "A missed yes costs 5, a needless call 1."


def score(y_true, y_pred, y_proba, y_train=None):
    yes, call = np.asarray(y_true) == "yes", np.asarray(y_pred) == "yes"
    return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))
"""


class _Chance(BaseEstimator):
    """Classifier stand-in: the column `p` is the chance of "yes"."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> _Chance:
        self.fitted_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.asarray(X["p"], dtype=float)
        return np.column_stack([1 - p, p])


def test__threshold__a_metric_file_s_metric__tuned_as_a_black_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.evaluate import fit_final_postprocess
    from autofit.core.postprocess import fit_threshold

    monkeypatch.setattr(evaluate_mod, "allowed_model_classes", lambda: (_Chance,))
    metric = tmp_path / "cost_metric.py"
    metric.write_text(LABEL_COST)
    # Overlapping chances: a missed yes costs 5, so the cheapest cut calls more
    # rows "yes" than the cut that maximizes F1 does.
    y = pd.Series(["no"] * 60 + ["yes"] * 20, name="target")
    chance = np.concatenate([np.linspace(0.05, 0.35, 60), np.linspace(0.2, 0.45, 20)])
    X = pd.DataFrame({"p": chance})
    work = tmp_path / "work"
    (work / "experiments_a" / "001_x").mkdir(parents=True)
    X.assign(target=y).to_csv(work / "train.csv", index=False)
    pipeline = Pipeline([("model", _Chance())])

    record = evaluate(
        pipeline,
        X=X,
        y=y,
        task="classification",
        metric="call_cost",
        custom_metric_path=str(metric),
        postprocess="threshold",
        experiment_name="x",
        experiment_dir=str(work / "experiments_a" / "001_x"),
        n_splits=4,
    )

    yes = (y == "yes").to_numpy()

    def cost(cut: float) -> float:
        call = chance > cut
        return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))

    f1_cut = fit_threshold(chance, yes, "f1_macro")
    assert record["metrics"]["score"] < cost(f1_cut)
    assert record["metrics"]["score_raw"] == pytest.approx(1.25)  # argmax: no one
    state = fit_final_postprocess(
        work / "experiments_a",
        {"001_x": 1},
        step=BUILT_IN["threshold"],
        data_path=str(work / "train.csv"),
        target="target",
        task="classification",
        metric="call_cost",
        custom_metric_path=str(metric),
    )
    assert cost(state["threshold"]) == pytest.approx(record["metrics"]["score"])
    assert state["threshold"] < f1_cut


@pytest.mark.parametrize(
    ("name", "metric", "metric_file", "message"),
    [
        ("threshold", "roc_auc", False, "tunes accuracy or f1_macro, or a metric"),
        ("cut_points", "call_cost", True, "not a metric file's"),
    ],
)
def test__check_postprocess__metric_it_cannot_tune__refused(
    name: str, metric: str, metric_file: bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_postprocess(name, metric, None, metric_file=metric_file)


def test__check_postprocess__threshold_with_a_metric_file__accepted() -> None:
    check_postprocess("threshold", "call_cost", "classification", 2, metric_file=True)


def test__check_custom_metric__built_in_threshold_on_its_metric__timed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cost_metric.py"
    path.write_text(LABEL_COST)
    labels = pd.Series(["no", "no", "yes"] * 10, name="churn")

    check_custom_metric(load_custom_metric(path), labels, "classification", "threshold")
    monkeypatch.setattr(evaluate_mod, "POSTPROCESS_SECONDS", 0.0)
    with pytest.raises(ValueError, match="must take under 0s"):
        check_custom_metric(
            load_custom_metric(path), labels, "classification", "threshold"
        )


@pytest.mark.parametrize(
    ("name", "state", "text"),
    [
        (
            "cut_points",
            {"grades": [1.0, 2.0, 3.0], "cut_points": [1.62, 2.4]},
            "cut points 1.620, 2.400 between grades 1 to 3",
        ),
        ("temperature", {"scale": 1.04}, "temperature scale 1.040"),
        ("threshold", {"classes": ["e", "p"], "threshold": 0.381}, "calls 'p' when"),
        ("call_cost post-processing", {"anything": 1}, None),
    ],
)
def test__fitted_text__each_built_in_step__its_values_in_words(
    name: str, state: dict, text: str | None
) -> None:
    from autofit.core.postprocess import fitted_text

    said = fitted_text(name, state)

    assert said is None if text is None else said.startswith(text)


def test__load_and_retrain__repeats_and_a_subset_of_rows__cut_points_still_align(
    tmp_path: Path,
) -> None:
    # Two repeats over 60 of the 80 rows, shuffled: each prediction must meet
    # its own row's grade, or the cut points would not recover the grades.
    rows = np.random.default_rng(5).permutation(80)[:60]
    session, X, y = _graded_session(tmp_path, repeats=2, rows=rows)
    af = Autofit(task="regression", metric="qwk", postprocess="cut_points")
    af.metric_ = "qwk"
    X_prep, y_prep, af.train_target_ = af._prepare_data(X, y)

    af._load_and_retrain(session, X_prep, y_prep)

    assert af.predict(X).tolist() == y.tolist()


# A step that changes the predictions in place: it must not reach the session's
# own out-of-fold arrays.
SHIFTS_IN_PLACE = """\
import numpy as np

NAME = "abs_error"
GREATER_IS_BETTER = False
DESCRIPTION = "Mean absolute error."


def score(y_true, y_pred, y_proba, y_train=None):
    return float(np.mean(np.abs(np.asarray(y_true) - y_pred)))


def fit(y_true, y_pred, y_proba, y_train=None):
    return float(np.mean(np.asarray(y_true) - y_pred))


def transform(state, y_pred, y_proba):
    y_pred += state
    return y_pred, y_proba
"""


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__a_step_that_changes_predictions_in_place__oof_kept_raw(
    tmp_path: Path,
) -> None:
    metric = tmp_path / "metric.py"
    metric.write_text(SHIFTS_IN_PLACE)
    X, y = _graded_frame()
    exp = tmp_path / "experiments_a" / "001_x"
    exp.mkdir(parents=True)

    record = evaluate(
        Pipeline([("model", _Squeezed(squeeze=1.0))]),
        X=X,
        y=y + 0.5,  # the model predicts every row 0.5 too low
        task="regression",
        metric="abs_error",
        custom_metric_path=str(metric),
        experiment_name="x",
        experiment_dir=str(exp),
        n_splits=4,
    )

    assert record["metrics"]["score"] == pytest.approx(0.0)
    assert record["metrics"]["score_raw"] == pytest.approx(0.5)
    saved = np.load(exp / "oof_preds.npy")[0]
    rows = np.load(exp / "oof_indices.npy")
    assert saved == pytest.approx(X["a"].to_numpy()[rows])


def test__greedy_select__a_blend_the_metric_fails_on__skipped_not_fatal() -> None:
    from autofit.core.ensemble import _greedy_select

    good = np.array([[1.0, 2.0, 3.0]])
    candidates = {"a": good, "b": good + 0.1, "bad": good + 5}

    def score(stack: np.ndarray) -> float:
        if stack.max() > 4:  # any blend with "bad" in it
            raise RuntimeError("no")
        return -float(np.abs(stack - good).mean())

    picked = _greedy_select(candidates, score, lower_is_better=False, max_size=5)

    assert picked == ["a"]


def test__greedy_ensemble__with_a_step__blend_scores_kept_for_the_next_rerun(
    tmp_path: Path,
) -> None:
    from autofit.core.ensemble import greedy_ensemble

    y = np.array([1.0, 2.0, 3.0, 4.0])
    for i, shift in enumerate([0.3, -0.2, 0.1]):
        d = tmp_path / f"00{i + 1}_x"
        d.mkdir()
        (d / "result.json").write_text('{"status": "success"}')
        np.save(d / "oof_preds.npy", (y + shift)[None, :])
    calls = []

    def rmse(y_true: np.ndarray, pred: np.ndarray, proba: object) -> float:
        calls.append(1)
        return float(np.sqrt(np.mean((np.asarray(y_true) - pred) ** 2)))

    def run() -> dict:
        calls.clear()
        return greedy_ensemble(
            rmse,
            y,
            experiments_dir=str(tmp_path),
            task="regression",
            metric="rmse",
            lower_is_better=True,
            raw_metric_fn=rmse,
        )

    first = run()
    computed = len(calls)
    second = run()

    assert {k: v for k, v in second.items() if k != "_avg_oof"} == {
        k: v for k, v in first.items() if k != "_avg_oof"
    }
    assert len(calls) < computed  # the search's blends came from the cache
    # A rewritten member's blends are scored again.
    np.save(tmp_path / "002_x" / "oof_preds.npy", (y + 0.05)[None, :])
    run()
    assert len(calls) > 1


def test__check_custom_metric__a_transform_with_labels_the_target_lacks__refused(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metric.py"
    path.write_text(
        THRESHOLD.replace(
            'return np.where(y_proba[:, 1] > state, "yes", "no"), y_proba',
            "return y_proba[:, 1] > state, y_proba",
        )
    )

    with pytest.raises(ValueError, match="labels the target does not have"):
        check_custom_metric(load_custom_metric(path), LABELS, "classification")


def test__grades__more_than_the_cap__refused_toward_rmse() -> None:
    from autofit.core.postprocess import MAX_GRADES, grades

    with pytest.raises(ValueError, match="score it as a quantity with rmse"):
        grades(np.arange(MAX_GRADES + 1))


def test__fit_cut_points__a_grade_with_no_predictions__finite_cut_points() -> None:
    y = np.array([2.0, 2.0, 3.0, 3.0])  # the lowest grade, 1, never comes true
    pred = np.array([2.0, 2.1, 2.9, 3.0])

    cuts = fit_cut_points(pred, y, np.array([1.0, 2.0, 3.0]))

    assert np.all(np.isfinite(cuts))
    json.dumps(cuts.tolist(), allow_nan=False)
    graded = np.array([1, 2, 3])[np.searchsorted(cuts, pred, side="right")]
    assert graded.tolist() == [2, 2, 3, 3]


def test__fit__regression_metric_with_a_classification_task__refused(
    tmp_path: Path,
) -> None:
    X, y = _graded_frame()

    with pytest.raises(ValueError, match="'rmse' scores the target as a regression"):
        Autofit(metric="rmse", working_dir=str(tmp_path)).fit(X, y)


def _two_experiment_session(tmp_path: Path, failed_last: bool) -> Path:
    """Two experiments; the first's record holds an ensemble of both."""
    work = tmp_path / "work"
    session = work / "experiments_a"
    X, y = _graded_frame()
    session.mkdir(parents=True)
    X.assign(target=y).to_csv(work / "train.csv", index=False)
    records = []
    for i, name in enumerate(["001_a", "002_b"]):
        exp = session / name
        exp.mkdir()
        with open(exp / "pipeline.pkl", "wb") as f:
            cloudpickle.dump(Pipeline([("model", _Squeezed(squeeze=1.0))]), f)
        records.append(
            {"name": name[4:], "status": "success", "dir": str(exp)}
            | {"metrics": {"score": 0.5 - 0.1 * i}}
        )
    records[0]["ensemble"] = {"weights": {"001_a": 1.0, "002_b": 1.0}, "score": 0.45}
    records[0]["metrics"]["score_ensemble"] = 0.45
    if failed_last:
        records[1]["metrics"]["ensemble_error"] = "RuntimeError: no"
    (session / "experiments.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    budget = {"max_iterations": 2, "metric": "rmse", "greater_is_better": False}
    (session / "_budget.json").write_text(json.dumps(budget))
    return session


@pytest.mark.parametrize("failed_last", [True, False])
def test__ensemble_failed_on_the_latest_experiment__no_older_ensemble_stands_in(
    tmp_path: Path, failed_last: bool
) -> None:
    from autofit.session.progress import build_progress

    session = _two_experiment_session(tmp_path, failed_last)
    X, y = _graded_frame()
    af = Autofit(task="regression", metric="rmse")
    af.metric_ = "rmse"
    X_prep, y_prep, af.train_target_ = af._prepare_data(X, y)

    af._load_and_retrain(session, X_prep, y_prep)
    progress = build_progress(session.parent, session_id="x", phase="done")

    assert (af.ensemble_pipelines_ == []) is failed_last
    assert (progress.ensemble_score is None) is failed_last


@pytest.mark.usefixtures("squeezed_allowed")
def test__evaluate__the_ensemble_fails__recorded_and_the_experiment_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("no blends")

    monkeypatch.setattr(evaluate_mod, "greedy_ensemble", fails)

    record = _evaluate(tmp_path / "experiments_a", "001_x", "cut_points")

    assert record["status"] == "success"
    assert record["metrics"]["ensemble_error"] == "RuntimeError: no blends"
    logged = (tmp_path / "experiments_a" / "experiments.jsonl").read_text()
    assert "ensemble_error" in logged


def test__weighted_metric__validation_rows_only_for_threshold_and_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.evaluate import compute_session_ensemble, fit_final_postprocess

    monkeypatch.setattr(evaluate_mod, "allowed_model_classes", lambda: (_Chance,))
    metric = tmp_path / "metric.py"
    metric.write_text("""\
import numpy as np

NAME = "weighted_error"
GREATER_IS_BETTER = False
DESCRIPTION = "Fraction of mistakes weighted by exposure."
SAMPLE_WEIGHT_COLUMN = "exposure"


def score(y_true, y_pred, y_proba, y_train=None, sample_weight=None):
    assert len(y_train) == 6
    return np.average(np.asarray(y_true) != y_pred, weights=sample_weight)
""")
    # A cut below 0.3 saves the costly positive at the expense of two negatives.
    data = pd.DataFrame(
        {
            "fold": [-1, 1, 0, -1, 1, 0],
            "p": [0.2, 0.3, 0.4, 0.9, 0.45, 0.8],
            "target": [0, 1, 0, 1, 0, 1],
            "exposure": [80, 10, 1, 90, 2, 1],
        }
    )
    path = tmp_path / "train.csv"
    data.to_csv(path, index=False)
    session = tmp_path / "experiments"
    session.mkdir()
    (session / "_budget.json").write_text(json.dumps({"postprocess": "threshold"}))
    for name in ("first", "second"):
        (session / name).mkdir()
        record = evaluate(
            Pipeline([("model", _Chance())]),
            data_path=str(path),
            task="classification",
            metric="weighted_error",
            custom_metric_path=str(metric),
            postprocess="threshold",
            experiment_name=name,
            experiment_dir=str(session / name),
        )
        assert record["metrics"]["score"] == pytest.approx(3 / 14)
        assert record["metrics"]["score_raw"] == pytest.approx(10 / 14)

    assert record["metrics"]["score_ensemble"] == pytest.approx(3 / 14)
    result = compute_session_ensemble(
        str(session),
        data_path=str(path),
        target="target",
        task="classification",
        metric="weighted_error",
        custom_metric_path=str(metric),
    )
    assert result["score_raw"] == pytest.approx(10 / 14)
    state = fit_final_postprocess(
        session,
        {"first": 1},
        step=BUILT_IN["threshold"],
        data_path=str(path),
        target="target",
        task="classification",
        metric="weighted_error",
        custom_metric_path=str(metric),
    )
    assert state["threshold"] < 0.3
