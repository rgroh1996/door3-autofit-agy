"""Tests for path resolution in autofit.core.evaluate."""

from __future__ import annotations

import importlib
import json
import warnings
from pathlib import Path
from typing import Any

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from autofit.core.evaluate import (
    METRIC_FUNCTIONS,
    _auto_n_repeats,
    _call_metric,
    _check_cv_config,
    _check_join_keys,
    _per_repeat_scores,
    _predefined_fold_splits,
    _resolve_data_path,
    _resolve_output_paths,
    evaluate,
    fit_workers,
    transform_steps,
)

evaluate_mod = importlib.import_module("autofit.core.evaluate")


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (500, 5),
        (2499, 5),
        (2500, 3),
        (9999, 3),
        (10_000, 2),
        (29_999, 2),
        (30_000, 1),
        (100_000, 1),
    ],
)
def test__auto_n_repeats__size_thresholds__returns_expected_count(
    n: int, expected: int
) -> None:
    assert _auto_n_repeats(n) == expected


def test__per_repeat_scores__regression__scores_each_repeat_separately() -> None:
    y = np.array([0.0, 1.0, 2.0])
    oof_preds = np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])

    def rmse(y_true: np.ndarray, pred: np.ndarray, proba: None) -> float:
        return float(np.sqrt(np.mean((y_true - pred) ** 2)))

    scores = _per_repeat_scores(
        rmse,
        y,
        oof_preds,
        None,
        is_classification=False,
        y_train=None,
    )

    # Perfect first repeat, off-by-one second: distinct per-repeat scores
    # instead of one score on the prediction average.
    assert scores == [0.0, 1.0]


def test__per_repeat_scores__classification__argmax_per_repeat_probas() -> None:
    y = np.array([0, 1])
    oof_probas = np.array(
        [
            [[0.9, 0.1], [0.2, 0.8]],  # both correct
            [[0.4, 0.6], [0.3, 0.7]],  # first row wrong
        ]
    )

    def accuracy(y_true: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> float:
        return float(np.mean(y_true == pred))

    scores = _per_repeat_scores(
        accuracy,
        y,
        None,
        oof_probas,
        is_classification=True,
        y_train=None,
    )

    assert scores == [1.0, 0.5]


@pytest.mark.parametrize(
    "labels",
    [(0, 1), (1, 2), (0, 2), (-1, 1), ("no", "yes")],
)
def test__average_precision__any_two_labels__second_sorted_class_is_positive(
    labels: tuple,
) -> None:
    # The second sorted class (whose chance is proba[:, 1]) is ranked perfectly,
    # so AP is 1.0 whatever the labels are; with sklearn's default pos_label=1,
    # {1, 2} scored it backwards and {0, 2} and strings raised.
    low, high = labels
    y_true = np.array([high, high, low, low, low])
    proba = np.array([[0.1, 0.9], [0.2, 0.8], [0.6, 0.4], [0.7, 0.3], [0.9, 0.1]])
    fn = METRIC_FUNCTIONS["average_precision"]

    score = _call_metric(fn, y_true, None, proba, y_train=y_true)

    assert score == pytest.approx(1.0)


def test__average_precision__fold_with_one_class__positive_from_train_labels() -> None:
    y_train = np.array([1, 2, 1, 2])
    y_true = np.array([1, 1])  # no class 2 in this fold
    proba = np.array([[0.8, 0.2], [0.7, 0.3]])
    fn = METRIC_FUNCTIONS["average_precision"]

    with pytest.warns(UserWarning, match="No positive class"):
        score = _call_metric(fn, y_true, None, proba, y_train=y_train)

    assert score == 0.0


def test__average_precision__three_classes__raises() -> None:
    y = np.array([0, 1, 2])
    proba = np.full((3, 3), 1 / 3)

    with pytest.raises(ValueError, match="two classes"):
        _call_metric(METRIC_FUNCTIONS["average_precision"], y, None, proba, y_train=y)


def test__log_loss_metric__val_fold_missing_class__scored_with_train_labels() -> None:
    # 3 training classes, but the scored fold has only classes 0 and 1 present.
    y_train = np.array([0, 1, 2, 0, 1, 2])
    y_true = np.array([0, 1, 0, 1])
    proba = np.array(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1]]
    )
    fn = METRIC_FUNCTIONS["log_loss"]

    score = _call_metric(fn, y_true, np.argmax(proba, axis=1), proba, y_train=y_train)

    assert np.isfinite(score)


def test__log_loss_metric__float32_rows_off_one__no_warning_same_score() -> None:
    # Float32 probabilities whose rows miss one by rounding, as TabPFN and its
    # blends return them.
    rng = np.random.default_rng(0)
    exact = rng.dirichlet(np.ones(9), size=200)
    proba = (exact * 1.0001).astype(np.float32)
    y = rng.integers(0, 9, size=200)
    fn = METRIC_FUNCTIONS["log_loss"]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        score = _call_metric(fn, y, None, proba, y_train=np.arange(9))

    assert score == pytest.approx(
        _call_metric(fn, y, None, exact, y_train=np.arange(9)), rel=1e-6
    )


def test__resolve_output_paths__main_file_given__infers_session_and_log(
    tmp_path: Path,
) -> None:
    main_file = tmp_path / "experiments_x" / "002_foo" / "train.py"
    main_file.parent.mkdir(parents=True)

    experiment_dir, experiments_dir, log_path = _resolve_output_paths(
        None, None, None, "foo", str(main_file)
    )

    assert Path(experiment_dir) == main_file.parent
    assert Path(experiments_dir) == main_file.parent.parent
    assert Path(log_path) == main_file.parent.parent / "experiments.jsonl"


def test__resolve_output_paths__explicit_paths__unchanged(tmp_path: Path) -> None:
    out = _resolve_output_paths(
        str(tmp_path / "exp"),
        str(tmp_path / "sess"),
        str(tmp_path / "sess" / "log.jsonl"),
        "foo",
        str(tmp_path / "ignored" / "train.py"),
    )
    assert out == (
        str(tmp_path / "exp"),
        str(tmp_path / "sess"),
        str(tmp_path / "sess" / "log.jsonl"),
    )


def test__resolve_output_paths__no_main_file__falls_back_to_new_experiment(
    tmp_path: Path,
) -> None:
    (tmp_path / "train.py").write_text("# template\n")
    session = tmp_path / "experiments_x"

    experiment_dir, experiments_dir, log_path = _resolve_output_paths(
        None, str(session), None, "foo", None
    )

    assert Path(experiment_dir).name == "001_foo"
    assert Path(experiment_dir).parent == session
    assert (Path(experiment_dir) / "train.py").exists()
    assert Path(log_path) == session / "experiments.jsonl"


class _StubClassifier(BaseEstimator):
    """Minimal classifier accepted via a patched model whitelist."""

    def fit(self, X: object, y: object) -> "_StubClassifier":
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        return np.tile([0.4, 0.6], (len(X), 1))


class _FailingClassifier(_StubClassifier):
    def fit(self, X: object, y: object) -> "_StubClassifier":
        raise RuntimeError("boom")


def _run_evaluate(tmp_path: Path, model: object) -> dict:
    X = pd.DataFrame({"a": range(20), "b": [0, 1] * 10})
    y = pd.Series([0, 1] * 10, name="target")
    exp_dir = tmp_path / "001_test"
    exp_dir.mkdir()
    return evaluate(
        Pipeline([("model", model)]),
        X=X,
        y=y,
        task="classification",
        metric="roc_auc",
        experiment_name="test",
        experiment_dir=str(exp_dir),
        n_splits=2,
    )


def test__evaluate__success__records_runtime_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evaluate_mod, "allowed_model_classes", lambda: (_StubClassifier,)
    )
    record = _run_evaluate(tmp_path, _StubClassifier())
    assert record["status"] == "success"
    assert record["metrics"]["runtime_s"] >= 0
    logged = json.loads(
        (tmp_path / "experiments.jsonl").read_text().strip().splitlines()[-1]
    )
    assert logged["metrics"]["runtime_s"] == record["metrics"]["runtime_s"]


def test__evaluate__error__records_runtime_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evaluate_mod, "allowed_model_classes", lambda: (_FailingClassifier,)
    )
    record = _run_evaluate(tmp_path, _FailingClassifier())
    assert record["status"] == "error"
    assert "boom" in record["metrics"]["error"]
    assert record["metrics"]["runtime_s"] >= 0


def test__evaluate__unknown_task__raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown task 'survival'"):
        evaluate(
            Pipeline([("model", _StubClassifier())]),
            X=pd.DataFrame({"a": [1, 2]}),
            y=pd.Series([0, 1]),
            task="survival",
            metric="roc_auc",
            experiment_name="test",
            experiment_dir=str(tmp_path),
        )


def test__resolve_data_path__relative__anchored_to_working_directory(
    tmp_path: Path,
) -> None:
    session = tmp_path / "experiments_x"

    # `train.csv` sits next to the session directory, not in it, and must
    # resolve there whatever the process cwd is.
    assert _resolve_data_path("train.csv", str(session)) == str(tmp_path / "train.csv")


def test__resolve_data_path__absolute__unchanged(tmp_path: Path) -> None:
    absolute = str(tmp_path / "elsewhere" / "train.csv")

    assert _resolve_data_path(absolute, str(tmp_path / "experiments_x")) == absolute


def test__evaluate__relative_data_path__loads_from_a_foreign_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evaluate_mod, "allowed_model_classes", lambda: (_StubClassifier,)
    )
    working_dir = tmp_path / "work"
    exp_dir = working_dir / "experiments_x" / "002_probe"
    exp_dir.mkdir(parents=True)
    frame = pd.DataFrame({"a": range(20), "b": [0, 1] * 10, "target": [0, 1] * 10})
    frame.to_csv(working_dir / "train.csv", index=False)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    record = evaluate(
        Pipeline([("model", _StubClassifier())]),
        data_path="train.csv",
        task="classification",
        metric="roc_auc",
        experiment_name="probe",
        experiment_dir=str(exp_dir),
        n_splits=2,
    )

    assert record["status"] == "success"


def test__register_session_modules_by_value__adhoc_module__pipeline_reloads(
    tmp_path: Path,
) -> None:
    # An agent can load a transformer from another experiment's train.py under
    # an ad-hoc module name; the pickle must survive that module's absence.
    import importlib.util
    import sys

    import cloudpickle

    from autofit.core.evaluate import _register_session_modules_by_value

    mod_path = tmp_path / "adhoc_helper.py"
    mod_path.write_text(
        "class Doubler:\n    def transform(self, x):\n        return x * 2\n"
    )
    spec = importlib.util.spec_from_file_location("m_adhoc_test", mod_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m_adhoc_test"] = mod
    spec.loader.exec_module(mod)
    try:
        obj = mod.Doubler()
        by_reference = cloudpickle.dumps(obj)
        _register_session_modules_by_value(tmp_path)
        by_value = cloudpickle.dumps(obj)
        del sys.modules["m_adhoc_test"]
        assert cloudpickle.loads(by_value).transform(3) == 6
        with pytest.raises(ModuleNotFoundError):
            cloudpickle.loads(by_reference)
    finally:
        sys.modules.pop("m_adhoc_test", None)
        cloudpickle.unregister_pickle_by_value(mod)


def test__check_unique_name__name_of_a_successful_experiment__raises(
    tmp_path: Path,
) -> None:
    from autofit.core.evaluate import _check_unique_name

    log = tmp_path / "experiments.jsonl"
    log.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                {"name": "svd300", "status": "success"},
                {"name": "svd400", "status": "error"},
            ]
        )
        + "\n"
    )

    # A failed attempt leaves its name free to retry.
    _check_unique_name(str(log), "svd400")
    _check_unique_name(str(log), "svd500")
    _check_unique_name(str(tmp_path / "missing.jsonl"), "svd300")
    with pytest.raises(ValueError, match="already belongs to a successful"):
        _check_unique_name(str(log), "svd300")


def test__check_based_on__no_earlier_experiment_that_ran__warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autofit.core.evaluate import _check_based_on

    exps = tmp_path / "experiments_x"
    for name in ("002_ratio", "003_not_run", "005_later"):
        (exps / name).mkdir(parents=True)
        (exps / name / "train.py").write_text("")
    (exps / "experiments.jsonl").write_text(
        "".join(
            json.dumps({"name": n, "dir": str(exps / n)}) + "\n"
            for n in ("002_ratio", "005_later")
        )
    )
    this = str(exps / "004_bins")

    for base in (None, "baseline", "002_ratio"):
        _check_based_on(base, this, str(exps))
    assert capsys.readouterr().out == ""
    for base in ("ratio", "003_not_run", "005_later", "004_bins"):
        _check_based_on(base, this, str(exps))
    assert capsys.readouterr().out.count("Warning: based_on=") == 4


def test__compute_session_ensemble__merged_session__stamps_last_record(
    tmp_path: Path,
) -> None:
    import numpy as np
    import pandas as pd

    from autofit.core.evaluate import compute_session_ensemble

    rng = np.random.default_rng(0)
    n = 40
    y = rng.integers(0, 2, n)
    pd.DataFrame({"a": rng.normal(size=n), "target": y}).to_csv(
        tmp_path / "train.csv", index=False
    )
    session = tmp_path / "experiments_x"
    session.mkdir()
    lines = []
    for i, noise in enumerate((0.3, 0.4), start=1):
        d = session / f"{i:03d}_m{i}"
        d.mkdir()
        proba1 = np.clip(y + rng.normal(0, noise, n), 0.01, 0.99)
        np.save(d / "oof_probas.npy", np.stack([np.column_stack([1 - proba1, proba1])]))
        (d / "result.json").write_text('{"status": "success"}')
        lines.append(
            json.dumps(
                {
                    "name": f"m{i}",
                    "status": "success",
                    "metrics": {"score": 0.8},
                    "dir": str(d),
                }
            )
        )
    (session / "experiments.jsonl").write_text("\n".join(lines) + "\n")

    result = compute_session_ensemble(
        str(session),
        data_path=str(tmp_path / "train.csv"),
        target="target",
        task="classification",
        metric="roc_auc",
    )
    assert result is not None and set(result["weights"]) <= {"001_m1", "002_m2"}
    records = [
        json.loads(line)
        for line in (session / "experiments.jsonl").read_text().splitlines()
    ]
    assert records[-1]["ensemble"]["score"] == result["score"]
    assert records[-1]["metrics"]["score_ensemble"] == result["score"]
    assert (session / "leaderboard.md").exists()
    assert (session / "best_ensemble_oof_probas.npy").exists()


def test__compute_session_ensemble__partial_oof_coverage__scores_covered_rows(
    tmp_path: Path,
) -> None:
    # Single-fold sessions save OOF arrays for a subset of rows; the ensemble
    # must score on those rows instead of rejecting every candidate.
    import numpy as np
    import pandas as pd

    from autofit.core.evaluate import compute_session_ensemble

    rng = np.random.default_rng(0)
    n, covered = 40, 20
    y = rng.integers(0, 2, n)
    pd.DataFrame({"a": rng.normal(size=n), "target": y}).to_csv(
        tmp_path / "train.csv", index=False
    )
    session = tmp_path / "experiments_x"
    session.mkdir()
    idx = np.arange(covered)
    lines = []
    for i, noise in enumerate((0.3, 0.4), start=1):
        d = session / f"{i:03d}_m{i}"
        d.mkdir()
        proba1 = np.clip(y[idx] + rng.normal(0, noise, covered), 0.01, 0.99)
        np.save(d / "oof_probas.npy", np.stack([np.column_stack([1 - proba1, proba1])]))
        np.save(d / "oof_indices.npy", idx)
        (d / "result.json").write_text('{"status": "success"}')
        lines.append(
            json.dumps(
                {
                    "name": f"m{i}",
                    "status": "success",
                    "metrics": {"score": 0.8},
                    "dir": str(d),
                }
            )
        )
    (session / "experiments.jsonl").write_text("\n".join(lines) + "\n")

    result = compute_session_ensemble(
        str(session),
        data_path=str(tmp_path / "train.csv"),
        target="target",
        task="classification",
        metric="roc_auc",
    )
    assert result is not None and set(result["weights"]) <= {"001_m1", "002_m2"}


class _Doubler(TransformerMixin, BaseEstimator):
    """A custom step that stores nothing in `fit`, as many agent-written ones."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_Doubler":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X * 2


def test__transform_steps__last_step_stores_nothing__applies_every_step() -> None:
    X = np.array([[1.0, 5.0], [2.0, 6.0]])
    features = Pipeline(
        [("first", FunctionTransformer(lambda X: X[:, :1])), ("double", _Doubler())]
    ).fit(X)

    assert transform_steps(features, X).tolist() == [[2.0], [4.0]]


@pytest.mark.parametrize("labels", [[1, 2], ["no", "yes"]])
@pytest.mark.parametrize("metric", ["accuracy", "f1_macro"])
def test__per_repeat_scores__labels_not_column_positions__scored_as_labels(
    labels: list, metric: str
) -> None:
    y = pd.Series(labels * 2)
    perfect = np.array([[[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]]])

    scores = _per_repeat_scores(
        METRIC_FUNCTIONS[metric],
        y,
        None,
        perfect,
        is_classification=True,
        y_train=y,
    )

    assert scores == [1.0]


def test__package__evaluate__the_function_train_py_imports() -> None:
    import autofit.core as core

    assert core.evaluate is evaluate and callable(core.evaluate)


def test__run_folds_in_parallel__fold_overruns__timeout_and_its_next_api_call_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    from autofit.core import models

    monkeypatch.setattr(models, "_authorize", lambda: None)
    called = threading.Event()
    finished = threading.Event()

    def run_fold(train_idx: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
        try:
            time.sleep(2.5)  # past the experiment's deadline
            return models._call_with_retry(called.set)
        finally:
            finished.set()

    folds = [(0, 0, 1, np.arange(3), np.arange(3))]
    with pytest.raises(evaluate_mod._ExperimentTimeout):
        evaluate_mod._run_folds_in_parallel(
            run_fold, folds, n_repeats=1, timeout=1, n_cells=9
        )

    assert finished.wait(5) and not called.is_set()


@pytest.mark.parametrize("stoppable", [True, False])
def test__run_folds_in_parallel__stop__ends_only_a_stoppable_run(
    monkeypatch: pytest.MonkeyPatch, stoppable: bool
) -> None:
    import threading
    import time

    from autofit import hooks
    from autofit.core import models

    monkeypatch.setattr(models, "_authorize", lambda: None)
    called = threading.Event()
    finished = threading.Event()

    def run_fold(train_idx: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
        try:
            hooks.send_command({"type": "stop"})
            time.sleep(1.5)  # past one poll of the wait loop
            models._call_with_retry(called.set)
            return np.zeros(len(val_idx))
        finally:
            finished.set()

    def run() -> list[np.ndarray]:
        folds = [(0, 0, 1, np.arange(3), np.arange(3))]
        return evaluate_mod._run_folds_in_parallel(
            run_fold, folds, n_repeats=1, timeout=60, n_cells=9
        )

    try:
        if stoppable:
            with hooks.stoppable(), pytest.raises(hooks.Stopped):
                run()
        else:
            assert len(run()) == 1
        assert finished.wait(5)
    finally:
        hooks.reset()

    assert called.is_set() is not stoppable


def test__run_folds_in_parallel__stopped_before__no_fold_runs() -> None:
    from autofit import hooks

    ran: list[int] = []
    folds = [(0, 0, 1, np.arange(3), np.arange(3))]
    hooks.send_command({"type": "stop"})

    try:
        with hooks.stoppable(), pytest.raises(hooks.Stopped):
            evaluate_mod._run_folds_in_parallel(
                lambda train_idx, val_idx: ran.append(1),
                folds,
                n_repeats=1,
                timeout=60,
                n_cells=9,
            )
    finally:
        hooks.reset()

    assert not ran


def test__evaluate__stopped_during_the_server_job__raised_and_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import hooks

    _server_cv_on(monkeypatch, hooks.Stopped("stopped"))
    ran: list[int] = []
    monkeypatch.setattr(
        evaluate_mod, "_run_folds_in_parallel", lambda *a, **k: ran.append(1)
    )

    with pytest.raises(hooks.Stopped):
        _run_evaluate(tmp_path, _StubClassifier())

    assert not ran
    log = tmp_path / "experiments.jsonl"
    assert not log.exists() or not log.read_text().strip()


@pytest.mark.parametrize(
    ("control", "marked", "owner", "refused"),
    [
        ({}, False, False, False),
        ({"approval": True}, False, False, True),
        ({"paused": True}, False, False, True),
        ({"approval": True}, True, False, False),  # `run.py`'s gate let it through
        ({"approval": True}, False, True, False),  # the host's own setup run
    ],
)
def test__check_gate__train_py_run_directly_under_approval_or_pause__refused(
    tmp_path: Path, control: dict, marked: bool, owner: bool, refused: bool
) -> None:
    import os

    from autofit import steering

    work = tmp_path / "work"
    train_py = work / "experiments_ab" / "005_ratio" / "train.py"
    train_py.parent.mkdir(parents=True)
    train_py.write_text("")
    steering.write_control(work, **control, owner=os.getpid() if owner else 1)
    if marked:
        steering.mark_running(train_py)

    def check() -> None:
        evaluate_mod._check_gate(str(train_py.parents[1]), str(train_py.parent))

    if refused:
        with pytest.raises(evaluate_mod.NotThroughTheGate, match="python run.py"):
            check()
    else:
        check()


def test__evaluate__approval_on_and_not_through_run_py__refused_and_not_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import steering

    monkeypatch.setattr(
        evaluate_mod, "allowed_model_classes", lambda: (_StubClassifier,)
    )
    work = tmp_path / "work"
    exp_dir = work / "experiments_ab" / "005_ratio"
    exp_dir.mkdir(parents=True)
    steering.write_control(work, approval=True, owner=1)

    with pytest.raises(evaluate_mod.NotThroughTheGate):
        evaluate(
            Pipeline([("model", _StubClassifier())]),
            X=pd.DataFrame({"a": range(20), "b": [0, 1] * 10}),
            y=pd.Series([0, 1] * 10, name="target"),
            task="classification",
            metric="roc_auc",
            experiment_name="ratio",
            experiment_dir=str(exp_dir),
            n_splits=2,
        )

    assert not (exp_dir.parent / "experiments.jsonl").exists()


_LOCKED_CV = {"n_splits": 8, "n_repeats": 1, "single_fold": False, "random_state": 42}


@pytest.mark.parametrize(
    ("key", "value"),
    [("n_splits", 5), ("n_repeats", 3), ("single_fold", True), ("random_state", 7)],
)
def test__check_cv_config__call_differs_from_the_session__raises(
    tmp_path: Path, key: str, value: object
) -> None:
    (tmp_path / "_cv_config.json").write_text(json.dumps(_LOCKED_CV))

    _check_cv_config(str(tmp_path), **_LOCKED_CV)
    with pytest.raises(ValueError, match=f"CV setup is locked.*{key}"):
        _check_cv_config(str(tmp_path), **{**_LOCKED_CV, key: value})


def test__check_join_keys__step_joins_other_than_the_session__raises(
    tmp_path: Path,
) -> None:
    from autofit.core.transforms import ExtraTablesTransformer

    class Features(ExtraTablesTransformer):
        def transform(self, X: pd.DataFrame) -> pd.DataFrame:
            return X

    def pipeline(keys: dict[str, str]) -> Pipeline:
        step = Features(extra_tables={"orders": pd.DataFrame()}, join_keys=keys)
        return Pipeline([("features", step), ("model", FunctionTransformer())])

    _check_join_keys(str(tmp_path), pipeline({}))  # no lock: a session without
    (tmp_path / "_cv_config.json").write_text(
        json.dumps({**_LOCKED_CV, "join_keys": {"orders": "customer"}})
    )

    _check_join_keys(str(tmp_path), pipeline({"orders": "customer"}))
    for keys in ({}, {"orders": "order_id"}):
        with pytest.raises(ValueError, match="join keys are locked"):
            _check_join_keys(str(tmp_path), pipeline(keys))


def test__predefined_fold_splits__negative_values__train_only() -> None:
    splits = list(_predefined_fold_splits(np.array([0, 1, -1, 0, 1, -1])))

    assert [val.tolist() for _, val in splits] == [[0, 3], [1, 4]]
    assert all({2, 5} <= set(train.tolist()) for train, _ in splits)


@pytest.mark.parametrize(
    ("n_cells", "cap", "expected"),
    [
        (0, None, 8),
        (5_000_000, None, 8),
        (10_000_000, None, 4),
        (32_000_000, None, 1),  # covertype: 581k rows x 55 columns
        (200_000_000, None, 1),  # the API's limit
        (1000, "2", 2),
        (10_000_000, "16", 4),
    ],
)
def test__fit_workers__table_size__fewer_at_once_as_it_grows(
    monkeypatch: pytest.MonkeyPatch, n_cells: int, cap: str | None, expected: int
) -> None:
    if cap is None:
        monkeypatch.delenv("AUTOFIT_FOLD_WORKERS", raising=False)
    else:
        monkeypatch.setenv("AUTOFIT_FOLD_WORKERS", cap)

    assert fit_workers(n_cells) == expected


@pytest.mark.parametrize(
    ("X", "n_folds", "memory_gb", "refused"),
    [
        # 1M cells, 8 folds at once: 8 MB a fold, about 0.8 GB
        (pd.DataFrame(np.zeros((100_000, 10))), 8, 1.0, False),
        # 40M cells, one fold at a time: 0.32 GB, about 4.2 GB
        (pd.DataFrame(np.zeros((1_000_000, 40))), 8, 5.0, False),
        (pd.DataFrame(np.zeros((1_000_000, 40))), 8, 4.0, True),
        # 100k cells of long text, 8 folds at once: 1 GB, about 104 GB
        (pd.DataFrame({"text": ["x" * 10_000] * 100_000}), 8, 64.0, True),
        # the same with one fold: only one in flight, about 13 GB
        (pd.DataFrame({"text": ["x" * 10_000] * 100_000}), 1, 64.0, False),
    ],
)
def test__check_memory__table__refused_past_the_machines_memory(
    monkeypatch: pytest.MonkeyPatch,
    X: pd.DataFrame,
    n_folds: int,
    memory_gb: float,
    refused: bool,
) -> None:
    sizes = {"SC_PAGE_SIZE": 1000, "SC_PHYS_PAGES": int(memory_gb * 1e6)}
    monkeypatch.setattr(evaluate_mod.os, "sysconf", sizes.__getitem__)

    if refused:
        with pytest.raises(evaluate_mod.TableTooLarge, match="Start again with fewer"):
            evaluate_mod._check_memory(X, n_folds)
    else:
        evaluate_mod._check_memory(X, n_folds)


def _server_cv_on(monkeypatch: pytest.MonkeyPatch, outcome: Exception) -> None:
    """Server CV taken for the stub model, with its one job ending in `outcome`."""
    monkeypatch.setattr(
        evaluate_mod, "allowed_model_classes", lambda: (_StubClassifier,)
    )
    monkeypatch.setattr(evaluate_mod.server_cv, "enabled", lambda: True)
    monkeypatch.setattr(evaluate_mod.server_cv, "supported", lambda pipeline: True)

    def job(*args: object, **kwargs: object) -> None:
        raise outcome

    monkeypatch.setattr(evaluate_mod.server_cv, "cross_val_predict_splits", job)


def test__evaluate__server_cv_refused_or_failed__folds_run_one_by_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _server_cv_on(monkeypatch, RuntimeError("[HTTP 422] no such model"))

    record = _run_evaluate(tmp_path, _StubClassifier())

    assert record["status"] == "success"
    assert "server_cv_job_s" not in record["metrics"]
    assert "Server CV not used (RuntimeError: [HTTP 422]" in capsys.readouterr().out


def test__evaluate__server_cv_out_of_time__experiment_fails_without_a_second_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _server_cv_on(monkeypatch, evaluate_mod.server_cv.JobTimeout("still pending"))
    ran: list[int] = []
    monkeypatch.setattr(
        evaluate_mod, "_run_folds_in_parallel", lambda *a, **k: ran.append(1)
    )

    record = _run_evaluate(tmp_path, _StubClassifier())

    assert record["status"] == "error" and not ran
    assert "time limit" in record["metrics"]["error"]


def test__evaluate__server_cv_past_the_token_limit__fails_without_running_each_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = evaluate_mod.UsageLimitReached("the TabPFN API's token limit is used up")
    _server_cv_on(monkeypatch, limit)
    ran: list[int] = []
    monkeypatch.setattr(
        evaluate_mod, "_run_folds_in_parallel", lambda *a, **k: ran.append(1)
    )

    record = _run_evaluate(tmp_path, _StubClassifier())

    assert record["status"] == "error" and not ran
    assert record["metrics"]["error"].startswith("UsageLimitReached: ")


@pytest.mark.parametrize(
    ("timeout", "n_folds", "limit", "expected"),
    [
        (1800, 1, None, 1800),  # one time-holdout fold
        (600, 3, None, 1800),  # the server runs a job's folds one after the other
        (1800, 8, None, 3300),  # under the hour one agent command may take
        (3000, 1, None, 3000),
        (4000, 1, None, 4000),  # never less than one fold's time
        (1800, 8, "7200", 6900),
    ],
)
def test__server_job_timeout__per_fold__capped_under_the_agents_command_limit(
    monkeypatch: pytest.MonkeyPatch,
    timeout: int,
    n_folds: int,
    limit: str | None,
    expected: int,
) -> None:
    if limit is None:
        monkeypatch.delenv("AUTOFIT_BASH_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("AUTOFIT_BASH_TIMEOUT_SECONDS", limit)

    assert evaluate_mod._server_job_timeout(timeout, n_folds) == expected


def test__command_deadline__the_workers_less_the_margin__none_outside_a_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.core.worker import EXPERIMENT_DEADLINE_ENV

    monkeypatch.delenv(EXPERIMENT_DEADLINE_ENV, raising=False)
    assert evaluate_mod._command_deadline() is None

    monkeypatch.setenv(EXPERIMENT_DEADLINE_ENV, "1000000.0")
    assert (
        evaluate_mod._command_deadline() == 1000000.0 - evaluate_mod._COMMAND_MARGIN_S
    )


def test__check_cv_config__predefined_folds__only_single_fold_locked(
    tmp_path: Path,
) -> None:
    # With a `fold` column the counts and the seed do not apply, so a session set
    # up before they were left out (`n_splits: 8`) still takes the same calls.
    (tmp_path / "_cv_config.json").write_text(json.dumps(_LOCKED_CV))

    _check_cv_config(str(tmp_path), 5, 3, False, 7, predefined=True)
    with pytest.raises(ValueError, match="CV setup is locked.*single_fold"):
        _check_cv_config(str(tmp_path), 8, 1, True, 42, predefined=True)


def test__evaluate__metric_other_than_the_sessions__refused_and_not_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evaluate_mod, "allowed_model_classes", lambda: (_StubClassifier,)
    )
    budget = {"max_iterations": 20, "metric": "roc_auc", "greater_is_better": True}
    (tmp_path / "_budget.json").write_text(json.dumps(budget))
    exp_dir = tmp_path / "002_accuracy"
    exp_dir.mkdir()

    with pytest.raises(ValueError, match="metric is locked for this session"):
        evaluate(
            Pipeline([("model", _StubClassifier())]),
            X=pd.DataFrame({"a": range(20), "b": [0, 1] * 10}),
            y=pd.Series([0, 1] * 10, name="target"),
            task="classification",
            metric="accuracy",
            experiment_name="accuracy",
            experiment_dir=str(exp_dir),
            n_splits=2,
        )

    assert not (tmp_path / "experiments.jsonl").exists()


def _store_means(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame
) -> np.ndarray:
    """A prediction that depends on the group column and the steps' feature."""
    means = (
        pd.Series(np.asarray(y_train), index=X_train.index)
        .groupby(X_train["store"].to_numpy())
        .mean()
    )
    base = X_test["store"].map(means).fillna(float(np.mean(y_train)))
    return (base + 0.01 * X_test["a2"]).to_numpy()


def _fake_tabpfn_api(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """The TabPFN client's fit, predict and server CV, recording what they get."""
    from tabpfn_client import TabPFNRegressor

    from autofit.core import models

    sent: list[dict] = []
    monkeypatch.setattr(models, "_authorize", lambda: None)

    def record(model: TabPFNRegressor, X: pd.DataFrame, categorical: object) -> None:
        config = model._get_tabpfn_config()
        sent.append(
            {
                "presets": config.presets,
                "group_col": config.group_col,
                "categorical": categorical,
                "columns": list(X.columns),
            }
        )

    def fit(self: TabPFNRegressor, X: pd.DataFrame, y: pd.Series) -> object:
        record(self, X, self._get_tabpfn_config().categorical_features_indices)
        self.fake_train_ = (X.copy(), y.copy())
        return self

    def predict(
        self: TabPFNRegressor, X: pd.DataFrame, output_type: str = "mean"
    ) -> np.ndarray:
        return _store_means(*self.fake_train_, X)

    def cross_val_predict_splits(
        self: TabPFNRegressor, splits: Any, *, output_type: str
    ) -> list[np.ndarray]:
        outputs = []
        for x_train, y_train, x_test, arguments in splits:
            record(self, x_train, arguments["categorical_features_indices"])
            outputs.append(_store_means(x_train, y_train, x_test))
        return outputs

    monkeypatch.setattr(TabPFNRegressor, "fit", fit)
    monkeypatch.setattr(TabPFNRegressor, "predict", predict)
    monkeypatch.setattr(
        TabPFNRegressor, "cross_val_predict_splits", cross_val_predict_splits
    )
    return sent


def test__evaluate__zero_inflated_preset__same_model_and_score_locally_and_on_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.models import get_model

    sent = _fake_tabpfn_api(monkeypatch)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=40),
            "store": [f"s{i % 5}" for i in range(40)],
            "kind": [i % 3 for i in range(40)],
        }
    )
    y = pd.Series(np.where(rng.random(40) < 0.6, 0.0, rng.gamma(2.0, size=40)))
    model = get_model(
        "tabpfn-regressor", presets=["zero_inflated"], categorical_features=["kind"]
    )
    pipeline = Pipeline(
        [
            ("double", FunctionTransformer(lambda X: X.assign(a2=X["a"] * 2))),
            ("model", model),
        ]
    )

    records = {}
    for server in ("0", "1"):
        monkeypatch.setenv("AUTOFIT_SERVER_CV", server)
        exp_dir = tmp_path / f"00{server}_presets"
        exp_dir.mkdir()
        records[server] = evaluate(
            pipeline,
            X=X,
            y=y,
            task="regression",
            metric="rmse",
            experiment_name=f"presets_{server}",
            experiment_dir=str(exp_dir),
            n_splits=4,
        )

    local, server = records["0"], records["1"]
    assert local["status"] == server["status"] == "success"
    assert "server_cv_job_s" not in local["metrics"]
    assert "server_cv_job_s" in server["metrics"]
    # Each fold's model gets the preset, and `kind` keeps its marking, on
    # either path.
    assert (
        sent
        == [
            {
                "presets": ["zero_inflated"],
                "group_col": None,
                "categorical": [2],
                "columns": ["a", "store", "kind", "a2"],
            }
        ]
        * 8
    )
    assert server["metrics"]["score"] == pytest.approx(local["metrics"]["score"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"presets": "grouped", "group_col": "store"},
        {"presets": ["zero_inflated", "grouped"], "group_col": "store"},
        {"group_col": "store"},
    ],
)
def test__get_model__grouped_preset_or_group_col__refused(kwargs: dict) -> None:
    from autofit.core.models import get_model

    with pytest.raises(ValueError, match="`grouped` preset and `group_col`"):
        get_model("tabpfn-regressor", **kwargs)


class _CountsPerStoreInTransform(BaseEstimator, TransformerMixin):
    """Rows per store among the rows passed together: depends on the batch."""

    def fit(self, X: pd.DataFrame, y: object = None) -> _CountsPerStoreInTransform:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(store_n=X["store"].map(X["store"].value_counts()))


class _CountsPerStoreFromFit(BaseEstimator, TransformerMixin):
    """Rows per store learned from the training rows: the same for any batch."""

    def fit(self, X: pd.DataFrame, y: object = None) -> _CountsPerStoreFromFit:
        self.counts_ = X["store"].value_counts()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(store_n=X["store"].map(self.counts_).fillna(0.0))


class _NoiseAndCounts(BaseEstimator, TransformerMixin):
    """Rows per store among the rows passed together, beside a random column."""

    def fit(self, X: pd.DataFrame, y: object = None) -> _NoiseAndCounts:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(
            noise=np.random.default_rng().normal(size=len(X)),
            store_n=X["store"].map(X["store"].value_counts()),
        )


class _RandomNoise(BaseEstimator, TransformerMixin):
    """A new random column on every call: not judged by the check."""

    def fit(self, X: pd.DataFrame, y: object = None) -> _RandomNoise:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(noise=np.random.default_rng().normal(size=len(X)))


def _store_table(n: int = 80) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(1)
    a = rng.normal(size=n)
    # `a2`: the column the fake model reads.
    X = pd.DataFrame({"a": a, "a2": a * 2, "store": [f"s{i % 5}" for i in range(n)]})
    return X, pd.Series(rng.normal(size=n))


@pytest.mark.parametrize(
    ("step", "fails"),
    [
        (_CountsPerStoreInTransform(), True),
        (_CountsPerStoreFromFit(), False),
        (_RandomNoise(), False),
        # A random column beside them does not hide the counts.
        (_NoiseAndCounts(), True),
        (FunctionTransformer(lambda X: X.assign(a2=X["a"] * 2)), False),
    ],
)
def test__evaluate__features_from_rows_transformed_together__experiment_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: object, fails: bool
) -> None:
    from autofit.core.models import get_model

    _fake_tabpfn_api(monkeypatch)
    monkeypatch.setenv("AUTOFIT_SERVER_CV", "0")
    X, y = _store_table()
    exp_dir = tmp_path / "001_rows"
    exp_dir.mkdir()

    record = evaluate(
        Pipeline([("step", step), ("model", get_model("tabpfn-regressor"))]),
        X=X,
        y=y,
        task="regression",
        metric="rmse",
        experiment_name="rows",
        experiment_dir=str(exp_dir),
        n_splits=4,
    )

    if fails:
        assert record["status"] == "error"
        assert "RowDependentFeatures" in record["metrics"]["error"]
        assert "store_n" in record["metrics"]["error"]
    else:
        assert record["status"] == "success"


ABS_ERROR_MEDIAN = """\
import numpy as np

NAME = "abs_error"
GREATER_IS_BETTER = False
DESCRIPTION = "Mean absolute error."
OUTPUT_TYPE = "median"


def score(y_true, y_pred, y_proba, y_train=None):
    return float(np.mean(np.abs(np.asarray(y_true) - y_pred)))
"""


def _fake_output_type_api(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The client's fit, predict and server CV, recording each output_type asked."""
    from tabpfn_client import TabPFNRegressor

    from autofit.core import models

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(models, "_authorize", lambda: None)

    def fit(self: TabPFNRegressor, X: pd.DataFrame, y: pd.Series) -> object:
        return self

    def predict(
        self: TabPFNRegressor, X: pd.DataFrame, output_type: str = "mean"
    ) -> np.ndarray:
        seen.append(("predict", output_type))
        return np.zeros(len(X))

    def cross_val_predict_splits(
        self: TabPFNRegressor, splits: Any, *, output_type: str
    ) -> list[np.ndarray]:
        seen.append(("server", output_type))
        return [np.zeros(len(x_val)) for _, _, x_val, _ in splits]

    monkeypatch.setattr(TabPFNRegressor, "fit", fit)
    monkeypatch.setattr(TabPFNRegressor, "predict", predict)
    monkeypatch.setattr(
        TabPFNRegressor, "cross_val_predict_splits", cross_val_predict_splits
    )
    return seen


@pytest.mark.parametrize(
    ("metric", "metric_file", "own", "expected"),
    [
        ("rmse", False, None, "mean"),
        ("rmse", False, "median", "median"),
        ("mae", False, None, "median"),
        ("mae", False, "mean", "mean"),
        ("abs_error", True, None, "median"),
        ("abs_error", True, "mean", "mean"),
    ],
)
def test__output_type__local_cv_server_cv_and_predict__same_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric: str,
    metric_file: bool,
    own: str | None,
    expected: str,
) -> None:
    """The experiment's own output_type, else the metric file's, else the metric's.

    Saved on the model in `pipeline.pkl`, which the final model is retrained from.
    """
    from autofit.core.autofit import Autofit
    from autofit.core.models import get_model

    seen = _fake_output_type_api(monkeypatch)
    custom_metric_path = None
    if metric_file:
        custom_metric_path = str(tmp_path / "metric.py")
        Path(custom_metric_path).write_text(ABS_ERROR_MEDIAN)
    X = pd.DataFrame({"a": np.arange(16, dtype=float)})
    y = pd.Series(np.arange(16, dtype=float))

    for server in ("0", "1"):
        monkeypatch.setenv("AUTOFIT_SERVER_CV", server)
        exp_dir = tmp_path / f"00{server}_run"
        exp_dir.mkdir()
        model = get_model("tabpfn-regressor", output_type=own)
        record = evaluate(
            Pipeline([("model", model)]),
            X=X,
            y=y,
            task="regression",
            metric=metric,
            custom_metric_path=custom_metric_path,
            experiment_name=f"run_{server}",
            experiment_dir=str(exp_dir),
            n_splits=4,
        )
        assert record["status"] == "success"
    assert seen == [("predict", expected)] * 4 + [("server", expected)]

    # The final model, retrained from the saved pipeline as `_retrain` does.
    seen.clear()
    with open(exp_dir / "pipeline.pkl", "rb") as f:
        saved = cloudpickle.load(f)
    assert saved.steps[-1][1].output_type == expected
    af = Autofit(task="regression")
    af.metric_ = metric
    af.use_ensemble = False
    af._fit_dtypes_ = {"a": np.dtype("float64")}
    af._fit_allnull_columns_ = []
    af.best_pipeline_ = clone(saved).fit(X, y)
    af.predict(X)

    assert seen == [("predict", expected)]


def test__evaluate__output_type_set_after_get_model_not_mean_or_median__refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.models import get_model

    seen = _fake_output_type_api(monkeypatch)
    model = get_model("tabpfn-regressor").set_params(output_type="mode")

    with pytest.raises(ValueError, match="output_type must be one of"):
        evaluate(
            Pipeline([("model", model)]),
            X=pd.DataFrame({"a": np.arange(8, dtype=float)}),
            y=pd.Series(np.arange(8, dtype=float)),
            task="regression",
            metric="rmse",
            experiment_name="mode",
            experiment_dir=str(tmp_path / "001_mode"),
            n_splits=2,
        )
    assert seen == []


def test__output_type__ensemble__each_member_predicts_with_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autofit.core.autofit import Autofit
    from autofit.core.models import get_model

    seen = _fake_output_type_api(monkeypatch)
    X = pd.DataFrame({"a": [1.0, 2.0]})
    af = Autofit(task="regression")
    af.metric_ = "rmse"
    af._fit_dtypes_ = {"a": np.dtype("float64")}
    af._fit_allnull_columns_ = []
    af.ensemble_pipelines_ = [
        Pipeline([("model", get_model("tabpfn-regressor", output_type=own))])
        for own in ("median", "mean")
    ]
    af.ensemble_weights_ = [1.0, 1.0]

    af.predict(X)

    assert sorted(seen) == [("predict", "mean"), ("predict", "median")]


class _TrainingRowsWeight(TransformerMixin, BaseEstimator):
    """Weights a training row by its `a` and its label; other rows get -1.

    The model must never see the -1: it drops the column at predict.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "_TrainingRowsWeight":  # noqa: N803
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:  # noqa: N803
        above = (X["a"] > X["a"].mean()).to_numpy()
        return X.assign(w=1.0 + above + 2.0 * np.asarray(y))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        return X.assign(w=-1.0)


def _weighted_proba(X_test: pd.DataFrame, weights: np.ndarray) -> np.ndarray:  # noqa: N803
    """What the fake API predicts: it depends on the training rows' weights."""
    p = 1.0 / (1.0 + np.exp(-(X_test["a"].to_numpy() - weights.sum() / 2.0) / 5.0))
    return np.column_stack([1.0 - p, p])


def _fake_weighted_api(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """The client's fit, predict and server CV, faked; returns the weights sent."""
    from tabpfn_client import TabPFNClassifier

    from autofit.core import models

    sent: list[np.ndarray] = []

    def fit(
        self: Any,
        X: pd.DataFrame,  # noqa: N803
        y: object,
        sample_weight: object = None,
        label_reliability: object = None,
        **kwargs: object,
    ) -> Any:
        assert list(X.columns) == ["a"]
        self.weights_ = np.asarray(sample_weight)
        self.model_id_ = "fitted"  # what the client's `__sklearn_is_fitted__` reads
        sent.append(self.weights_)
        return self

    def predict_proba(self: Any, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        assert list(X.columns) == ["a"]
        return _weighted_proba(X, self.weights_)

    def splits(self: Any, splits: Any, **kwargs: object) -> list[np.ndarray]:
        outputs = []
        for _, _, x_test, arguments in splits:
            weights = np.asarray(arguments["sample_weight"])
            sent.append(weights)
            outputs.append(_weighted_proba(x_test, weights))
        return outputs

    monkeypatch.setattr(models, "_authorize", lambda: None)
    monkeypatch.setattr(TabPFNClassifier, "fit", fit)
    monkeypatch.setattr(TabPFNClassifier, "predict_proba", predict_proba)
    monkeypatch.setattr(TabPFNClassifier, "cross_val_predict_splits", splits)
    return sent


@pytest.mark.parametrize("server", ["1", "0"], ids=["server-cv", "local-folds"])
def test__evaluate__weight_column__same_weights_and_score_on_both_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: str
) -> None:
    from autofit.core.models import get_model

    X = pd.DataFrame({"a": np.arange(40.0)})
    y = pd.Series(([0] * 10 + [1] * 10) * 2, name="target")
    folds = list(
        evaluate_mod.StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(
            X, y
        )
    )
    # The weights each fold's training rows get from a step fitted on them and
    # their labels only.
    expected = []
    for train, _ in folds:
        a = X["a"].iloc[train]
        expected.append(
            1.0 + (a > a.mean()).to_numpy() + 2.0 * y.iloc[train].to_numpy()
        )
    monkeypatch.setenv("AUTOFIT_SERVER_CV", server)
    sent = _fake_weighted_api(monkeypatch)
    exp_dir = tmp_path / "001_weights"
    exp_dir.mkdir()

    record = evaluate(
        Pipeline(
            [
                ("weight", _TrainingRowsWeight()),
                ("model", get_model("tabpfn", sample_weight_column="w")),
            ]
        ),
        X=X,
        y=y,
        task="classification",
        metric="roc_auc",
        experiment_name="weights",
        experiment_dir=str(exp_dir),
        n_splits=4,
    )

    assert record["status"] == "success", record["metrics"]
    assert ("server_cv_job_s" in record["metrics"]) is (server == "1")
    assert sorted(map(tuple, sent)) == sorted(map(tuple, expected))
    oof = np.full(len(X), np.nan)
    for (train, val), weights in zip(folds, expected, strict=True):
        oof[val] = _weighted_proba(X.iloc[val], weights)[:, 1]
    assert record["metrics"]["score"] == pytest.approx(
        evaluate_mod.roc_auc_score(y, oof)
    )


_SEEN_UNLABELED: list[object] = []


class _RecordsUnlabeled(BaseEstimator, TransformerMixin):
    """Records what `unlabeled_rows()` gives its `fit()`: the rows' index, or None."""

    def fit(self, X: pd.DataFrame, y: object = None) -> _RecordsUnlabeled:
        from autofit.core import unlabeled_rows

        rows = unlabeled_rows()
        _SEEN_UNLABELED.append(None if rows is None else sorted(rows.index))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


@pytest.mark.parametrize("server", ["0", "1"])
@pytest.mark.parametrize("test_set", [True, False])
def test__evaluate__test_set__each_fold_fit_gets_its_validation_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: str, test_set: bool
) -> None:
    from autofit.core.models import get_model

    _fake_tabpfn_api(monkeypatch)
    monkeypatch.setenv("AUTOFIT_SERVER_CV", server)
    _SEEN_UNLABELED.clear()
    X, y = _store_table()
    config = {"n_splits": 4, "n_repeats": 1, "single_fold": False, "random_state": 42}
    (tmp_path / "_cv_config.json").write_text(
        json.dumps(config | ({"test_set": True} if test_set else {}))
    )
    exp_dir = tmp_path / "001_rows"
    exp_dir.mkdir()

    record = evaluate(
        Pipeline(
            [("seen", _RecordsUnlabeled()), ("model", get_model("tabpfn-regressor"))]
        ),
        X=X,
        y=y,
        task="regression",
        metric="rmse",
        experiment_name="rows",
        experiment_dir=str(exp_dir),
        experiments_dir=str(tmp_path),
        n_splits=4,
    )

    assert record["status"] == "success"
    folds = [sorted(v) for _, v in KFold(4, shuffle=True, random_state=42).split(X)]
    if test_set:
        # The row check's fit sees (a sample of) the first fold's validation rows,
        # each fold's fit sees all of its own.
        assert all(seen is not None for seen in _SEEN_UNLABELED)
        assert all(fold in _SEEN_UNLABELED for fold in folds)
    else:
        assert _SEEN_UNLABELED and all(seen is None for seen in _SEEN_UNLABELED)


def test__evaluate__test_set__features_from_rows_transformed_together_still_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.models import get_model

    _fake_tabpfn_api(monkeypatch)
    monkeypatch.setenv("AUTOFIT_SERVER_CV", "0")
    X, y = _store_table()
    (tmp_path / "_cv_config.json").write_text(
        json.dumps(
            {
                "n_splits": 4,
                "n_repeats": 1,
                "single_fold": False,
                "random_state": 42,
                "test_set": True,
            }
        )
    )
    exp_dir = tmp_path / "001_rows"
    exp_dir.mkdir()

    record = evaluate(
        Pipeline(
            [
                ("step", _CountsPerStoreInTransform()),
                ("model", get_model("tabpfn-regressor")),
            ]
        ),
        X=X,
        y=y,
        task="regression",
        metric="rmse",
        experiment_name="rows",
        experiment_dir=str(exp_dir),
        experiments_dir=str(tmp_path),
        n_splits=4,
    )

    assert record["status"] == "error"
    assert "unlabeled_rows()" in record["metrics"]["error"]


@pytest.mark.parametrize(
    ("a", "b", "differing"),
    [
        # Categories only one side has: pandas refuses `==` between them.
        (
            pd.DataFrame({"c": pd.Categorical(["x", "y"], categories=["x", "y", "z"])}),
            pd.DataFrame({"c": pd.Categorical(["x", "y"])}),
            [],
        ),
        (
            pd.DataFrame({"c": pd.Categorical(["x", "y"])}),
            pd.DataFrame({"c": pd.Categorical(["x", "x"])}),
            ["c"],
        ),
        # Nullable numbers with pd.NA.
        (
            pd.DataFrame({"n": pd.array([1, pd.NA], dtype="Int64")}),
            pd.DataFrame({"n": pd.array([1, pd.NA], dtype="Int64")}),
            [],
        ),
        (
            pd.DataFrame({"n": pd.array([1, pd.NA], dtype="Int64")}),
            pd.DataFrame({"n": pd.array([1, 2], dtype="Int64")}),
            ["n"],
        ),
        # A missing string on one side only is a difference.
        (
            pd.DataFrame({"s": pd.array(["a", pd.NA], dtype="string")}),
            pd.DataFrame({"s": pd.array(["a", "b"], dtype="string")}),
            ["s"],
        ),
        (
            pd.DataFrame({"b": pd.array([True, pd.NA], dtype="boolean")}),
            pd.DataFrame({"b": pd.array([True, pd.NA], dtype="boolean")}),
            [],
        ),
        # Repeated column names.
        (
            pd.DataFrame([[1, 2]], columns=["d", "d"]),
            pd.DataFrame([[1, 3]], columns=["d", "d"]),
            ["d"],
        ),
    ],
)
def test__differing_columns__categorical_nullable_and_repeated_columns(
    a: pd.DataFrame, b: pd.DataFrame, differing: list[str]
) -> None:
    assert evaluate_mod._differing_columns(a, b) == differing


def test__unlabeled_rows__changed_in_place__provided_rows_stay() -> None:
    from autofit.core.unlabeled import providing, unlabeled_rows

    rows = pd.DataFrame({"a": [1.0, None]})
    with providing(rows):
        got = unlabeled_rows()
        assert got is not None
        got["a"] = got["a"].fillna(0.0)
        got["b"] = 1

    assert rows.columns.tolist() == ["a"] and rows["a"].isna().sum() == 1
