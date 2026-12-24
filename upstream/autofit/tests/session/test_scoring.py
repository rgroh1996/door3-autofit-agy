"""Predicting and scoring with a finished session's model (fake TabPFN)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from fake_tabpfn import FakeTabPFNClassifier, FakeTabPFNRegressor
from session_helpers import (
    CALL_COST,
    CONFIG,
    HostHarness,
    call_cost,
    churn_csv,
    fake_env,
    orders_csv,
    yes_no,
)
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from autofit.core import Autofit, models
from autofit.core.evaluate import _resolve_metric
from autofit.records import experiment_dir_name
from autofit.session import scoring, sessions


@pytest.fixture
def fitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fitted churn session; returns its directory."""
    return _fit_session(tmp_path, monkeypatch)


@pytest.fixture
def fitted_with_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fitted churn session with `orders` joined on `customer_id`; its dir."""
    orders = orders_csv(tmp_path / "orders.csv")
    return _fit_session(
        tmp_path,
        monkeypatch,
        tables={"orders": str(orders)},
        table_keys={"orders": "customer_id"},
    )


def _fit_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tables: dict[str, str] | None = None,
    table_keys: dict[str, str] | None = None,
    *,
    csv: Path | None = None,
    target: str = "churn",
    config: dict | None = None,
) -> Path:
    """A fitted session in `tmp_path`: churn data, unless `csv` and its `target`."""
    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn", FakeTabPFNClassifier)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn-regressor", FakeTabPFNRegressor)
    h = HostHarness(tmp_path / "session")
    try:
        csv = csv or churn_csv(tmp_path / "train.csv", ids=bool(tables))
        h.request(
            {
                "type": "fit",
                "data": {"csv": str(csv), "target": target}
                | ({"tables": tables} if tables else {})
                | ({"table_keys": table_keys} if table_keys else {}),
                "config": config or CONFIG,
            },
        )
        result = h.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"))
    finally:
        h.close()
    assert result["type"] == "fit.result", result.get("message")
    return tmp_path / "session"


def test__predict_csv__new_rows__labels_and_probabilities(
    fitted: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=50)

    out = scoring.predict_csv(fitted, new)

    predictions = pd.read_csv(out["predictions"])
    assert out["rows"] == 50 and Path(out["predictions"]).name == "new.predictions.csv"
    assert list(predictions.columns) == ["prediction", "proba_False", "proba_True"]
    assert predictions[["proba_False", "proba_True"]].sum(axis=1).round(6).eq(1).all()


def test__score_csv__labeled_test_set__autofit_and_tabpfn_on_the_metric(
    fitted: Path, tmp_path: Path
) -> None:
    test = churn_csv(tmp_path / "test.csv", n=300)

    out = scoring.score_csv(fitted, test)

    assert out["metric"] == "roc_auc" and out["rows"] == 300
    assert 0.5 < out["autofit"] <= 1 and 0.5 < out["tabpfn"] <= 1


def test__score_csv__no_target_column__error(fitted: Path, tmp_path: Path) -> None:
    test = churn_csv(tmp_path / "test.csv", n=50)
    pd.read_csv(test).drop(columns=["churn"]).to_csv(test, index=False)

    with pytest.raises(ValueError, match="needs the target column 'churn'"):
        scoring.score_csv(fitted, test)


def test__score_csv__label_the_model_never_saw__error(
    fitted: Path, tmp_path: Path
) -> None:
    test = churn_csv(tmp_path / "test.csv", n=50)
    df = pd.read_csv(test)
    df["churn"] = df["churn"].astype(object)
    df.loc[0, "churn"] = 7
    df.to_csv(test, index=False)

    with pytest.raises(ValueError, match="never saw"):
        scoring.score_csv(fitted, test)


def _blank_first_targets(path: Path, target: str, n: int) -> tuple[Path, Path]:
    """`path` with the first `n` targets blanked, and its labeled rows alone."""
    df = pd.read_csv(path)
    df[target] = df[target].astype(object)
    df.loc[: n - 1, target] = None
    df.to_csv(path, index=False)
    labeled = path.with_name(f"labeled_{path.name}")
    df.iloc[n:].to_csv(labeled, index=False)
    return path, labeled


def test__score_csv__classification_rows_without_a_label__left_out_and_counted(
    fitted: Path, tmp_path: Path
) -> None:
    test, labeled = _blank_first_targets(
        churn_csv(tmp_path / "test.csv", n=300), "churn", 10
    )

    out = scoring.score_csv(fitted, test)

    want = scoring.score_csv(fitted, labeled)
    assert out["rows"] == 290 and out["unlabeled_rows"] == 10
    assert want["unlabeled_rows"] == 0
    assert out["autofit"] == pytest.approx(want["autofit"])
    assert out["tabpfn"] == pytest.approx(want["tabpfn"])


def test__score_csv__regression_rows_without_a_target__left_out_and_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 260)
    price = 3 * a + rng.normal(0, 0.1, 260)
    rows = pd.DataFrame({"a": a, "b": rng.normal(0, 1, 260), "price": price})
    rows.iloc[:200].to_csv(tmp_path / "train.csv", index=False)
    rows.iloc[200:].to_csv(tmp_path / "test.csv", index=False)
    session = _fit_session(
        tmp_path,
        monkeypatch,
        csv=tmp_path / "train.csv",
        target="price",
        config={**CONFIG, "metric": "rmse"},
    )
    test, labeled = _blank_first_targets(tmp_path / "test.csv", "price", 5)

    out = scoring.score_csv(session, test)

    want = scoring.score_csv(session, labeled)
    assert out["rows"] == 55 and out["unlabeled_rows"] == 5
    assert out["autofit"] == pytest.approx(want["autofit"])
    assert out["tabpfn"] == pytest.approx(want["tabpfn"])


def test__score_csv__integer_labels_and_a_blank__the_metric_gets_integers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, n in (("train.csv", 160), ("test.csv", 60)):
        rows = pd.read_csv(churn_csv(tmp_path / name, n=n))
        rows["churn"] = rows["churn"].astype(int)
        rows.to_csv(tmp_path / name, index=False)
    session = _fit_session(tmp_path, monkeypatch, csv=tmp_path / "train.csv")
    test, _ = _blank_first_targets(tmp_path / "test.csv", "churn", 3)
    seen = []
    call_metric = scoring._call_metric

    def recording(fn, y_true, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        seen.append(y_true.dtype)
        return call_metric(fn, y_true, *args, **kwargs)

    monkeypatch.setattr(scoring, "_call_metric", recording)

    scoring.score_csv(session, test)

    assert seen and all(dtype == np.int64 for dtype in seen)


def test__score_csv__no_row_has_a_label__error(fitted: Path, tmp_path: Path) -> None:
    test, _ = _blank_first_targets(churn_csv(tmp_path / "test.csv", n=50), "churn", 50)

    with pytest.raises(ValueError, match="no values in its target column 'churn'"):
        scoring.score_csv(fitted, test)


class _ThreeClassModel:
    """Stands in for a fitted three-class Autofit."""

    task = "classification"
    classes_ = np.array(["a", "b", "c"])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile([0.7, 0.2, 0.1], (len(X), 1))


def test__score__test_set_missing_a_class__log_loss_over_every_class() -> None:
    X = pd.DataFrame({"x": [0, 1]})
    log_loss, _ = _resolve_metric("log_loss", None)

    loss = scoring._score(
        _ThreeClassModel(),
        log_loss,
        X,
        pd.Series(["a", "b"]),
        pd.Series(["a", "b", "c"]),
    )

    assert loss == pytest.approx(-(np.log(0.7) + np.log(0.2)) / 2)


def test__predict_csv__columns_differ__missing_error_extra_copied_first(
    fitted: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=20)
    df = pd.read_csv(new)
    df.assign(note="x").to_csv(new, index=False)
    df.drop(columns=["tenure"]).to_csv(tmp_path / "lacking.csv", index=False)

    out = scoring.predict_csv(fitted, new)

    assert out["rows"] == 20 and out["dropped_columns"] == ["note"]
    predictions = pd.read_csv(out["predictions"])
    assert list(predictions.columns)[:2] == ["note", "prediction"]
    with pytest.raises(ValueError, match=r"lacks training columns: \['tenure'\]"):
        scoring.predict_csv(fitted, tmp_path / "lacking.csv")


def test__predict_and_score__new_lookup_tables__swapped_in_none_keeps_the_fit_ones(
    fitted_with_orders: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    swapped: list[dict] = []
    update = Autofit._update_pipeline_tables

    def spy(pipeline: object, extra_tables: dict) -> None:
        if extra_tables:
            swapped.append(extra_tables)
        update(pipeline, extra_tables)

    monkeypatch.setattr(Autofit, "_update_pipeline_tables", staticmethod(spy))
    new = churn_csv(tmp_path / "new.csv", n=50, ids=True)
    new_orders = orders_csv(tmp_path / "new_orders.csv", n_customers=50, seed=3)
    orders = pd.read_csv(new_orders)
    # A column the main table has too, which the fit's orders did not.
    orders.assign(tenure=1).to_csv(new_orders, index=False)

    kept = scoring.predict_csv(fitted_with_orders, new)
    kept_swaps = list(swapped)
    out = scoring.predict_csv(
        fitted_with_orders, new, tables={"orders": str(new_orders)}
    )
    predict_swaps = list(swapped)
    scored = scoring.score_csv(
        fitted_with_orders, new, tables={"orders": str(new_orders)}
    )

    assert kept["rows"] == 50 and kept_swaps == []
    assert out["rows"] == 50 and predict_swaps
    assert len(swapped) > len(predict_swaps)  # the score swapped them in too
    assert all(list(s) == ["orders"] and s["orders"].equals(orders) for s in swapped)
    # Plain TabPFN reads the main table alone, keys or not.
    assert scored["rows"] == 50 and 0 <= scored["autofit"] <= 1
    assert 0 <= scored["tabpfn"] <= 1


def test__predict_csv__lookup_tables_not_as_fit__refused(
    fitted_with_orders: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=20, ids=True)
    orders = orders_csv(tmp_path / "new_orders.csv", n_customers=20)
    pd.read_csv(orders).drop(columns=["amount"]).to_csv(
        tmp_path / "lacking.csv", index=False
    )

    with pytest.raises(ValueError, match="lookup tables are orders: give all"):
        scoring.predict_csv(fitted_with_orders, new, tables={"events": str(orders)})
    with pytest.raises(
        ValueError, match=r"'orders' lacks training columns: \['amount'\]"
    ):
        scoring.predict_csv(
            fitted_with_orders, new, tables={"orders": str(tmp_path / "lacking.csv")}
        )


def test__predict_csv__lookup_tables_for_a_session_without__refused(
    fitted: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=20)
    orders = orders_csv(tmp_path / "new_orders.csv", n_customers=20)

    with pytest.raises(ValueError, match="lookup tables are none"):
        scoring.predict_csv(fitted, new, tables={"orders": str(orders)})


def test__score_csv__unknown_label__error_before_the_baseline_refit(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = churn_csv(tmp_path / "test.csv", n=50)
    df = pd.read_csv(test)
    df["churn"] = df["churn"].astype(str)
    df.loc[0, "churn"] = "maybe"
    df.to_csv(test, index=False)

    def refit(*args: object) -> None:
        raise AssertionError("refit before the labels were checked")

    monkeypatch.setattr(scoring, "experiment_model", refit)

    with pytest.raises(ValueError, match="never saw"):
        scoring.score_csv(fitted, test)


def test__score_csv__experiments__reuse_members_and_fit_others_each_call(
    fitted: Path, tmp_path: Path
) -> None:
    test = churn_csv(tmp_path / "test.csv", n=300)

    first = scoring.score_csv(fitted, test, experiments=["1", "fake_exp_1", "2"])
    second = scoring.score_csv(fitted, test, experiments=["002_fake_exp_1"])

    baseline, other = first["experiments"]
    assert first["final_model"] == ["001_baseline"] and first["rows"] == 300
    assert baseline == {
        "experiment": "001_baseline",
        "fit_now": False,
        "score": first["autofit"],
    }
    assert first["tabpfn"] == first["autofit"]  # the same rows, the same model
    assert other["experiment"] == "002_fake_exp_1" and other["fit_now"]
    assert 0.5 < other["score"] <= 1
    assert second["experiments"][0]["fit_now"] is True
    assert "experiments" not in scoring.score_csv(fitted, test)


def test__experiment_dir_name__recorded_names_numbers_and_folders(
    tmp_path: Path,
) -> None:
    with (tmp_path / "experiments.jsonl").open("w") as log:
        for folder, name in [
            ("001_baseline", "baseline"),
            ("002_baseline", "adjusted baseline"),
            ("003_2", "ratios"),
            ("004_002_baseline", "other"),
            ("005_variant", "first variant"),
            ("006_variant", "second variant"),
        ]:
            path = tmp_path / folder
            path.mkdir()
            record = {"dir": str(path), "name": name, "status": "success"}
            log.write(json.dumps(record) + "\n")

    assert experiment_dir_name(tmp_path, "baseline", succeeded=True) == "001_baseline"
    for ref in ["2", "adjusted baseline", "002_baseline"]:
        assert experiment_dir_name(tmp_path, ref, succeeded=True) == "002_baseline"
    with pytest.raises(ValueError, match="ambiguous"):
        experiment_dir_name(tmp_path, "variant", succeeded=True)
    with pytest.raises(ValueError, match="number or name"):
        experiment_dir_name(tmp_path, "  ", succeeded=True)


def test__score_csv__label_comes_from_the_loaded_model(
    fitted: Path, tmp_path: Path
) -> None:
    session = next((fitted / "work").glob("experiments*"))
    (session / "final_model.json").write_text(json.dumps({"best": "002_fake_exp_1"}))
    test = churn_csv(tmp_path / "test.csv", n=50)

    assert scoring.score_csv(fitted, test)["final_model"] == ["001_baseline"]


def test__score_csv__unversioned_model_without_pipeline_map(
    fitted: Path, tmp_path: Path
) -> None:
    model = scoring.load_model(fitted)
    del model.fitted_pipelines_
    del model.final_experiments_
    del model.table_keys
    (fitted / sessions.MODEL_VERSIONS).unlink()
    (fitted / "model.pkl").write_bytes(cloudpickle.dumps(model))
    test = churn_csv(tmp_path / "test.csv", n=50)

    out = scoring.score_csv(fitted, test)

    assert out["final_model"] is None
    assert out["tabpfn"] == out["autofit"]


def test__score_csv__failed_or_unknown_experiment__refused_before_any_fit(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = churn_csv(tmp_path / "test.csv", n=50)
    session = next((fitted / "work").glob("experiments*"))
    (session / "004_broken").mkdir()
    with open(session / "experiments.jsonl", "a") as f:
        record = {
            "name": "broken",
            "status": "error",
            "dir": str(session / "004_broken"),
        }
        f.write(json.dumps(record) + "\n")
        f.write('{"status": "error"}\n')

    def refit(*args: object) -> None:
        raise AssertionError("fit before the experiments were checked")

    monkeypatch.setattr(Autofit, "_retrain", refit)

    with pytest.raises(ValueError, match="004_broken did not succeed"):
        scoring.score_csv(fitted, test, experiments=["2", "broken"])
    with pytest.raises(ValueError, match="no experiment '99'"):
        scoring.score_csv(fitted, test, experiments=["99"])
    with pytest.raises(ValueError, match="did not succeed"):
        scoring.predict_csv(fitted, test, experiment="4")


def test__predict_csv__experiment__its_predictions_in_a_file_naming_it(
    fitted: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=40)

    out = scoring.predict_csv(fitted, new, experiment="fake_exp_2")
    again = scoring.predict_csv(fitted, new, experiment="3")

    path = Path(out["predictions"])
    assert path.name == "new.003_fake_exp_2.predictions.csv"
    assert not (tmp_path / "new.predictions.csv").exists()
    assert out["experiment"] == {"experiment": "003_fake_exp_2", "fit_now": True}
    assert again["experiment"] == out["experiment"]
    predictions = pd.read_csv(path)
    assert list(predictions.columns) == ["prediction", "proba_False", "proba_True"]
    assert len(predictions) == 40


def test__score__experiments__a_table_final_model_first_tabpfn_last(
    fitted: Path, tmp_path: Path
) -> None:
    from autofit.session import control

    test = churn_csv(tmp_path / "holdout.csv", n=60)

    out = control.score(fitted, test, experiments=["2"], session_root=tmp_path)

    lines = out["text"].splitlines()
    assert lines[0] == "holdout.csv, 60 rows, roc_auc (higher is better)"
    assert [line.split()[0] for line in lines[1:4]] == [
        "final",
        "002_fake_exp_1",
        "plain",
    ]
    assert lines[1].startswith("final model (001)")
    assert lines[2].endswith(f"{out['experiments'][0]['score']:.4f}")
    assert lines[4] == "Fit on all training rows for this call: 002_fake_exp_1."


def test__predict_csv__text_in_a_numeric_column__counted_as_read_missing(
    fitted: Path, tmp_path: Path
) -> None:
    new = churn_csv(tmp_path / "new.csv", n=20)
    df = pd.read_csv(new).astype({"monthly": object})
    df.loc[[0, 3], "monthly"] = "n/a yet"
    df.to_csv(new, index=False)

    out = scoring.predict_csv(fitted, new)

    assert out["rows"] == 20 and out["coerced_to_missing"] == {"monthly": 2}


def test__predict_and_score__numeric_fold_column_at_fit__not_required_in_new_rows(
    fitted: Path, tmp_path: Path
) -> None:
    import cloudpickle

    # The session was fit on data with a predefined, numeric `Fold` column.
    with open(fitted / "train.pkl", "rb") as f:
        X_train, y_train = cloudpickle.load(f)
    X_train.insert(1, "Fold", np.arange(len(X_train)) % 4)
    with open(fitted / "train.pkl", "wb") as f:
        cloudpickle.dump((X_train, y_train), f)
    new = churn_csv(tmp_path / "new.csv", n=50)

    predicted = scoring.predict_csv(fitted, new)
    scored = scoring.score_csv(fitted, new)

    assert predicted["rows"] == 50 and predicted["coerced_to_missing"] == {}
    assert scored["rows"] == 50 and scored["coerced_to_missing"] == {}


def test__load_model__in_a_fresh_process__predicts_what_the_fitted_model_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess
    import sys

    from autofit.session import host as host_mod

    saved: dict = {}
    dump = host_mod._dump

    def keep_the_model(path: Path, obj: object) -> None:
        if path.name == "model.pkl":
            saved["model"] = obj  # the model as the fit left it, in memory
        dump(path, obj)

    monkeypatch.setattr(host_mod, "_dump", keep_the_model)
    session = _fit_session(tmp_path, monkeypatch)
    new = churn_csv(tmp_path / "new.csv", n=50)
    expected = saved["model"].predict_proba(pd.read_csv(new).drop(columns=["churn"]))

    # `autofit predict` loads model.pkl in a process of its own.
    script = (
        "import sys; from autofit.session import scoring; "
        "scoring.predict_csv(sys.argv[1], sys.argv[2])"
    )
    subprocess.run(
        [sys.executable, "-c", script, str(session), str(new)],
        env={**os.environ, **fake_env(tmp_path)},
        check=True,
    )

    predicted = pd.read_csv(tmp_path / "new.predictions.csv")
    np.testing.assert_allclose(
        predicted[["proba_False", "proba_True"]].to_numpy(), expected
    )


def test__predict_csv__model_saved_with_other_versions__refused_naming_them(
    fitted: Path, tmp_path: Path
) -> None:
    import json

    from autofit.session import sessions

    versions = json.loads((fitted / sessions.MODEL_VERSIONS).read_text())
    versions["python"] = "3.9"
    (fitted / sessions.MODEL_VERSIONS).write_text(json.dumps(versions))

    with pytest.raises(ValueError, match="saved with python 3.9; this is python 3"):
        scoring.predict_csv(fitted, churn_csv(tmp_path / "new.csv", n=20))


def test__predict__status_while_it_runs_and_after__the_file_then_the_predictions(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control

    new = churn_csv(tmp_path / "new.csv", n=20)
    predict_csv = scoring.predict_csv
    during: dict = {}

    def watched(*args: object, **kwargs: object) -> dict:
        during.update(control.status(fitted, session_root=tmp_path)["use"])
        return predict_csv(*args, **kwargs)

    monkeypatch.setattr(scoring, "predict_csv", watched)

    out = control.predict(fitted, new, session_root=tmp_path)
    after = control.status(fitted, session_root=tmp_path)["use"]

    assert during["kind"] == "predict" and during["running"]
    assert during["data"] == str(new.resolve()) and during["ended"] is None
    assert not after["running"] and after["ended"] and "error" not in after
    assert after["predictions"] == out["predictions"] and after["rows"] == 20


def test__score__status_after__both_numbers_or_the_error(
    fitted: Path, tmp_path: Path
) -> None:
    from autofit.session import control

    test = churn_csv(tmp_path / "test.csv", n=50)
    pd.read_csv(test).drop(columns=["churn"]).to_csv(tmp_path / "bare.csv", index=False)

    out = control.score(fitted, test, session_root=tmp_path)
    scored = control.status(fitted, session_root=tmp_path)["use"]
    with pytest.raises(ValueError, match="needs the target column"):
        control.score(fitted, tmp_path / "bare.csv", session_root=tmp_path)
    failed = control.status(fitted, session_root=tmp_path)["use"]

    assert scored["kind"] == "score" and not scored["running"]
    assert (scored["metric"], scored["rows"]) == (out["metric"], 50)
    assert (scored["autofit"], scored["tabpfn"]) == (out["autofit"], out["tabpfn"])
    assert failed["data"] == str((tmp_path / "bare.csv").resolve())
    assert not failed["running"] and "needs the target column" in failed["error"]


def test__predict__a_later_use_starts_meanwhile__its_record_stays(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control

    new = churn_csv(tmp_path / "new.csv", n=20)
    predict_csv = scoring.predict_csv
    later = {"id": "later", "kind": "score", "data": "/d/test.csv", "ended": None}
    during: dict = {}

    def scored_meanwhile(*args: object, **kwargs: object) -> dict:
        # A score starts while this prediction runs, and still runs after it.
        sessions.write_use(fitted, later | {"started": time.time()})
        during.update(control.status(fitted, session_root=tmp_path)["use"])
        return predict_csv(*args, **kwargs)

    monkeypatch.setattr(scoring, "predict_csv", scored_meanwhile)

    with sessions.holding_use_lock(fitted):
        control.predict(fitted, new, session_root=tmp_path)
        after = control.status(fitted, session_root=tmp_path)["use"]

    assert during["id"] == "later" and during["running"]
    assert after["id"] == "later" and after["running"] and after["ended"] is None


def test__predict__interrupted__ended_with_the_interrupt(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control

    def interrupted(*args: object, **kwargs: object) -> dict:
        raise KeyboardInterrupt

    monkeypatch.setattr(scoring, "predict_csv", interrupted)

    with pytest.raises(KeyboardInterrupt):
        control.predict(fitted, churn_csv(tmp_path / "new.csv"), session_root=tmp_path)
    use = control.status(fitted, session_root=tmp_path)["use"]

    assert not use["running"] and use["ended"]
    assert use["error"].startswith("KeyboardInterrupt")


def test__score__a_nan_score__null_so_status_stays_json(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from autofit.session import control

    def nan_score(*args: object, **kwargs: object) -> dict:
        return {"rows": 1, "metric": "r2", "autofit": float("nan"), "tabpfn": 0.5}

    monkeypatch.setattr(scoring, "score_csv", nan_score)

    control.score(fitted, churn_csv(tmp_path / "test.csv"), session_root=tmp_path)
    use = control.status(fitted, session_root=tmp_path)["use"]

    assert (use["autofit"], use["tabpfn"]) == (None, 0.5)
    json.dumps(use, allow_nan=False)


def test__metric_file__fit_continue_and_score__every_score_by_its_locked_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn", FakeTabPFNClassifier)
    csv = yes_no(churn_csv(tmp_path / "train.csv"))
    metric = tmp_path / "churn_metric.py"
    metric.write_text(CALL_COST)
    h = HostHarness(tmp_path / "session")
    try:
        h.request(
            {
                "type": "fit",
                "data": {"csv": str(csv), "target": "churn"},
                "config": {**CONFIG, "metric": None, "metric_file": str(metric)},
            },
        )
        first = h.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"))
        # The user's file changes; the session goes on with its own copy.
        metric.write_text(CALL_COST.replace("5 *", "50 *"))
        h.request({"type": "continue", "iterations": 1})
        second = h.wait_for(
            lambda e: (
                e["type"] == "fit.error"
                or (e["type"] == "fit.result" and e["round"] == 2)
            )
        )
    finally:
        h.close()
    assert first["type"] == "fit.result", first.get("message")
    assert second["type"] == "fit.result", second.get("message")

    session = tmp_path / "session"
    exps = next((session / "work").glob("experiments*"))
    budget = json.loads((exps / "_budget.json").read_text())
    assert budget["metric"] == "call_cost" and budget["greater_is_better"] is False
    assert budget["max_iterations"] > CONFIG["max_iterations"]  # grew; kept the rest
    baseline = json.loads((exps / "experiments.jsonl").read_text().splitlines()[0])
    y = pd.read_csv(session / "work" / "train.csv")["target"]
    oof = np.load(exps / "001_baseline" / "oof_probas.npy")[0]
    rows = np.load(exps / "001_baseline" / "oof_indices.npy")
    yes = list(np.unique(y)).index("yes")
    assert baseline["metrics"]["score"] == pytest.approx(
        call_cost(y.iloc[rows], oof[:, yes])
    )
    report = (exps / "report.html").read_text()
    assert "The metric file" in report and "A missed churner costs 5" in report

    test = yes_no(churn_csv(tmp_path / "test.csv", n=300))
    out = scoring.score_csv(session, test)
    predicted = pd.read_csv(scoring.predict_csv(session, test)["predictions"])
    assert out["metric"] == "call_cost"
    assert out["autofit"] == pytest.approx(
        call_cost(pd.read_csv(test)["churn"], predicted["proba_yes"].to_numpy())
    )


def _grades_csv(path: Path, n: int = 240, seed: int = 3) -> Path:
    """Grades 1 to 5 that the features predict well, squeezed toward the middle."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, n)
    grade = np.clip(np.round(3 + 1.2 * a + rng.normal(0, 0.4, n)), 1, 5).astype(int)
    pd.DataFrame({"a": a, "b": rng.normal(0, 1, n), "grade": grade}).to_csv(
        path, index=False
    )
    return path


def test__qwk_with_cut_points__fit_predict_and_score__grades_from_tuned_cut_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from autofit.core.postprocess import BUILT_IN, qwk, with_postprocess
    from autofit.session import control

    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn-regressor", FakeTabPFNRegressor)
    csv = _grades_csv(tmp_path / "train.csv")
    h = HostHarness(tmp_path / "session")
    try:
        h.request(
            {
                "type": "fit",
                "data": {"csv": str(csv), "target": "grade"},
                "config": {**CONFIG, "metric": "qwk", "postprocess": "cut_points"},
            },
        )
        result = h.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"))
    finally:
        h.close()
    assert result["type"] == "fit.result", result.get("message")

    session = tmp_path / "session"
    meta = json.loads((session / "session.json").read_text())
    assert meta["config"]["task"] == "regression"  # grades 1 to 5 look like classes
    assert sessions.setup_line(meta).startswith("qwk with cut_points · 4 folds")
    setup = control.status(session, session_root=tmp_path)["setup"]
    assert setup["postprocess"].startswith("cut points between the grades")
    exps = next((session / "work").glob("experiments*"))
    budget = json.loads((exps / "_budget.json").read_text())
    assert budget["postprocess"] == "cut_points"
    # The baseline's score is QWK after cut points tuned on its own OOF predictions.
    y = pd.read_csv(session / "work" / "train.csv")["target"]
    oof = np.load(exps / "001_baseline" / "oof_preds.npy")[0]
    rows = np.load(exps / "001_baseline" / "oof_indices.npy")
    baseline = json.loads((exps / "experiments.jsonl").read_text().splitlines()[0])
    tuned = with_postprocess(qwk, BUILT_IN["cut_points"])(y.iloc[rows], oof, None, y)
    assert baseline["metrics"]["score"] == pytest.approx(tuned)
    rounded = qwk(y.iloc[rows], oof, None, y)
    assert tuned > rounded
    # The score before the step is logged too, and shown.
    assert baseline["metrics"]["score_raw"] == pytest.approx(rounded)
    status = control.status(session, all_experiments=True, session_root=tmp_path)
    assert status["experiments"][0]["score_raw"] == pytest.approx(rounded)
    # Status shows the latest ensemble's, as it shows its score.
    records = [json.loads(line) for line in (exps / "experiments.jsonl").open()]
    ensembles = [r["metrics"] for r in records if "score_ensemble" in r["metrics"]]
    want = ensembles[-1].get("score_ensemble_raw") if ensembles else None
    assert status["ensemble_score_raw"] == want
    assert "before the step" in (exps / "leaderboard.md").read_text()

    test = _grades_csv(tmp_path / "test.csv", n=120, seed=4)
    predicted = pd.read_csv(scoring.predict_csv(session, test)["predictions"])
    scored = scoring.score_csv(session, test, experiments=["1"])
    truth = pd.read_csv(test)["grade"]
    assert predicted["prediction"].dtype == np.int64
    assert set(predicted["prediction"]) <= {1, 2, 3, 4, 5}
    assert scored["metric"] == "qwk"
    assert scored["autofit"] == pytest.approx(
        qwk(truth, predicted["prediction"], None, y)
    )
    assert scored["tabpfn"] is not None
    # The baseline's model with its own cut points, as plain TabPFN has them.
    assert scored["experiments"][0]["score"] == pytest.approx(scored["tabpfn"])
    report = (exps / "report.html").read_text()
    assert "cut points between the grades" in report
    # What the final model's step was fit to: in the results and the report.
    fitted = control.results(session, session_root=tmp_path)["postprocess"]
    final = json.loads((exps / "final_model.json").read_text())["postprocess"]
    assert fitted["step"] == "cut_points" and fitted["fitted"] == final["state"]
    assert fitted["text"].startswith("cut points ")
    assert fitted["text"] in report


# CALL_COST with its own post-processing: the threshold that minimizes the cost,
# and `score` costing the calls in `y_pred`.
TUNED_CALL_COST = """\
import numpy as np

NAME = "call_cost"
GREATER_IS_BETTER = False
DESCRIPTION = "A missed churner costs 5, a needless call 1; calls in y_pred."


def _cost(yes, call):
    return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))


def score(y_true, y_pred, y_proba, y_train=None):
    return _cost(np.asarray(y_true) == "yes", np.asarray(y_pred) == "yes")


def fit(y_true, y_pred, y_proba, y_train=None):
    column = list(np.unique(y_train)).index("yes")
    yes = np.asarray(y_true) == "yes"
    cuts = np.linspace(0.02, 0.3, 15)  # a missed churner costs more than a call
    best = min(cuts, key=lambda t: _cost(yes, y_proba[:, column] > t))
    return {"column": column, "threshold": float(best)}


def transform(state, y_pred, y_proba):
    call = y_proba[:, state["column"]] > state["threshold"]
    return np.where(call, "yes", "no"), y_proba
"""


def test__metric_file_with_its_own_step__predictions_and_score_use_its_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from autofit.core.postprocess import METRIC_FILE_STEP
    from autofit.session import control

    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn", FakeTabPFNClassifier)
    csv = yes_no(churn_csv(tmp_path / "train.csv"))
    metric = tmp_path / "churn_metric.py"
    metric.write_text(TUNED_CALL_COST)
    h = HostHarness(tmp_path / "session")
    try:
        h.request(
            {
                "type": "fit",
                "data": {"csv": str(csv), "target": "churn"},
                "config": {**CONFIG, "metric": None, "metric_file": str(metric)},
            },
        )
        result = h.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"))
    finally:
        h.close()
    assert result["type"] == "fit.result", result.get("message")

    session = tmp_path / "session"
    meta = json.loads((session / "session.json").read_text())
    assert "call_cost with its own post-processing" in sessions.setup_line(meta)
    setup = control.status(session, session_root=tmp_path)["setup"]
    assert setup["postprocess"] == METRIC_FILE_STEP
    exps = next((session / "work").glob("experiments*"))
    state = json.loads((exps / "final_model.json").read_text())["postprocess"]["state"]

    test = yes_no(churn_csv(tmp_path / "test.csv", n=300))
    predicted = pd.read_csv(scoring.predict_csv(session, test)["predictions"])
    called = np.where(predicted["proba_yes"] > state["threshold"], "yes", "no")
    argmax = np.where(predicted["proba_yes"] > 0.5, "yes", "no")
    assert predicted["prediction"].tolist() == called.tolist()
    assert (called != argmax).any()  # the step changed some labels
    truth = pd.read_csv(test)["churn"] == "yes"
    cost = np.mean(5 * (truth & (called == "no")) + 1 * (~truth & (called == "yes")))
    assert scoring.score_csv(session, test)["autofit"] == pytest.approx(cost)
    fitted = control.results(session, session_root=tmp_path)["postprocess"]
    assert fitted["fitted"] == state and fitted["text"] is None  # the file's own


@pytest.mark.parametrize(
    ("experiment", "suffix"),
    [(None, ".predictions.csv"), ("-v1", ".002_fake_exp_1.predictions.csv")],
)
def test__predict__background__own_process_then_wait_returns_predicted(
    fitted: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    experiment: str | None,
    suffix: str,
) -> None:
    from autofit.session import control

    # The process that predicts imports the fake model the session saved.
    here = str(Path(__file__).parent)
    monkeypatch.setenv("PYTHONPATH", here)
    new = churn_csv(tmp_path / "new.csv", n=30)
    if experiment:
        session = next((fitted / "work").glob("experiments*"))
        log = session / "experiments.jsonl"
        records = [json.loads(line) for line in log.read_text().splitlines()]
        records[1]["name"] = experiment
        log.write_text("".join(json.dumps(r) + "\n" for r in records))
        pipeline = Pipeline(
            [("model", DummyClassifier(strategy="constant", constant=True))]
        )
        (session / "002_fake_exp_1" / "pipeline.pkl").write_bytes(
            cloudpickle.dumps(pipeline)
        )

    started = control.predict(
        fitted, new, background=True, experiment=experiment, session_root=tmp_path
    )
    waited = control.wait(fitted, timeout_s=120, poll_s=0.2, session_root=tmp_path)
    use = control.status(fitted, session_root=tmp_path)["use"]

    assert started["running"] and started["use_id"] == use["id"]
    assert started["predictions"] == str(new.with_suffix(suffix))
    assert waited["woke"] == "predicted", (fitted / "predict.log").read_text()
    assert not use["running"] and "error" not in use and use["rows"] == 30
    predictions = pd.read_csv(use["predictions"])
    assert len(predictions) == 30
    if experiment:
        assert predictions["prediction"].all()
        assert use["experiment"] == {"experiment": "002_fake_exp_1", "fit_now": True}


def test__predict__background_bad_file__raises_with_the_reason(
    fitted: Path, tmp_path: Path
) -> None:
    from autofit.session import control

    bad = tmp_path / "bad.csv"
    bad.write_text("x\n1\n")

    started = control.predict(fitted, bad, background=True, session_root=tmp_path)
    waited = control.wait(fitted, timeout_s=120, poll_s=0.2, session_root=tmp_path)
    use = control.status(fitted, session_root=tmp_path)["use"]

    again = control.wait(fitted, timeout_s=5, poll_s=0.2, session_root=tmp_path)

    assert started["running"] and waited["woke"] == "predicted"
    assert "lacks training columns" in use["error"]
    assert again["woke"] == "finished"  # told once


def test__csv_cells__rows_times_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control

    monkeypatch.setenv("HOME", str(tmp_path))
    path = churn_csv(tmp_path / "new.csv", n=40)
    cells = 40 * len(pd.read_csv(path).columns)

    assert control.csv_cells(path) == cells
    assert control.csv_cells("~/new.csv") == cells  # as the user types it
    assert control.csv_cells(path, up_to=10) == cells  # stops after one chunk
    assert control.csv_cells(tmp_path / "missing.csv") == 0


def test__predict_and_score__background_prediction_runs__refused_with_progress(
    fitted: Path, tmp_path: Path
) -> None:
    from autofit.session import control

    new = churn_csv(tmp_path / "new.csv", n=20)
    running = {
        "id": "bg",
        "background": True,
        "kind": "predict",
        "data": "/d/big.csv",
        "started": time.time(),
        "ended": None,
        "members_done": 2,
        "members_total": 6,
    }

    with sessions.holding_use_lock(fitted):  # its process still runs
        sessions.write_use(fitted, running)
        with pytest.raises(
            ValueError, match=r"big.csv runs in the background \(2 of 6"
        ):
            control.predict(fitted, new, session_root=tmp_path)
        with pytest.raises(ValueError, match="runs in the background"):
            control.score(fitted, new, session_root=tmp_path)
        after = control.status(fitted, session_root=tmp_path)["use"]

    assert after["id"] == "bg" and after["running"]


def test__predict__test_set_session__other_rows_said_test_set_not(
    fitted: Path, tmp_path: Path
) -> None:
    from autofit.session import control

    test = churn_csv(tmp_path / "test.csv", n=20)
    meta = sessions.read_meta(fitted)
    meta["data"] = {**(meta.get("data") or {}), "test_set": str(test.resolve())}
    sessions.write_meta(fitted, meta)
    other = churn_csv(tmp_path / "other.csv", n=10)

    on_test = control.predict(fitted, test, session_root=tmp_path)
    on_other = control.predict(fitted, other, session_root=tmp_path)
    use = control.status(fitted, session_root=tmp_path)["use"]

    assert "were not among them" not in on_test["text"]
    assert "fit with test.csv as its rows to predict" in on_other["text"]
    assert use["text"] == on_other["text"]
    setup = control.status(fitted, session_root=tmp_path)["setup"]
    assert setup["test_set"] == str(test.resolve())


def test__predict__ensemble__progress_per_member_in_use(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.autofit import PREDICT_PROGRESS
    from autofit.session import control

    model = scoring.load_model(fitted)
    # Three members: the best pipeline three times over.
    model.ensemble_pipelines_ = [model.best_pipeline_] * 3
    model.ensemble_weights_ = [1.0, 1.0, 1.0]
    monkeypatch.setattr(scoring, "load_model", lambda session_dir: model)
    rows = pd.read_csv(churn_csv(tmp_path / "x.csv", n=10)).drop(columns=["churn"])
    calls: list[tuple[int, int]] = []

    token = PREDICT_PROGRESS.set(lambda done, total: calls.append((done, total)))
    try:
        model.predict(rows)
    finally:
        PREDICT_PROGRESS.reset(token)
    control.predict(
        fitted, churn_csv(tmp_path / "new.csv", n=10), session_root=tmp_path
    )
    use = control.status(fitted, session_root=tmp_path)["use"]

    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert (use["members_done"], use["members_total"]) == (3, 3)


def test__predict__ensemble__each_member_on_the_callers_tabpfn(
    fitted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings

    model = scoring.load_model(fitted)
    model.ensemble_pipelines_ = [model.best_pipeline_] * 3
    model.ensemble_weights_ = [1.0, 1.0, 1.0]
    rows = pd.read_csv(churn_csv(tmp_path / "x.csv", n=10)).drop(columns=["churn"])
    endpoint = settings.parse("http://gpu:8080")
    seen = []
    predict = model._pipeline_predict

    def recorded(*args: object) -> object:
        seen.append(settings.endpoint())
        return predict(*args)

    monkeypatch.setattr(model, "_pipeline_predict", recorded)
    with settings.using(endpoint):
        # The fake TabPFN answers wherever the setting points.
        model.predict(rows)

    # In the members' worker threads too: the setting is the caller's alone.
    assert seen == [endpoint] * 3


def test__fit__test_set__kept_flagged_for_the_folds_and_in_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control

    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn", FakeTabPFNClassifier)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn-regressor", FakeTabPFNRegressor)
    csv = churn_csv(tmp_path / "train.csv")
    test = churn_csv(tmp_path / "test.csv", n=15)
    h = HostHarness(tmp_path / "session")
    try:
        h.request(
            {
                "type": "fit",
                "data": {"csv": str(csv), "target": "churn", "test_set": str(test)},
                "config": CONFIG,
            },
        )
        result = h.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"))
    finally:
        h.close()
    session = tmp_path / "session"
    cv = next(session.glob("work/experiments_*/_cv_config.json"))

    assert result["type"] == "fit.result", result.get("message")
    assert len(pd.read_pickle(session / "test_set.pkl")) == 15
    assert json.loads(cv.read_text())["test_set"] is True
    status = control.status(session, session_root=tmp_path)
    assert status["setup"]["test_set"] == str(test)


def test__score_csv__metric_weights_from_labeled_test_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metric = tmp_path / "metric.py"
    metric.write_text("""\
import numpy as np

NAME = "weighted_accuracy"
GREATER_IS_BETTER = True
DESCRIPTION = "Accuracy weighted by tenure."
SAMPLE_WEIGHT_COLUMN = "tenure"


def score(y_true, y_pred, y_proba, sample_weight=None):
    return np.average(np.asarray(y_true) == y_pred, weights=sample_weight)
""")
    session = _fit_session(
        tmp_path,
        monkeypatch,
        config={**CONFIG, "metric": None, "metric_file": str(metric)},
    )
    test, labeled = _blank_first_targets(
        churn_csv(tmp_path / "test.csv", n=120), "churn", 3
    )
    rows = pd.read_csv(labeled)
    pred = pd.read_csv(scoring.predict_csv(session, labeled)["predictions"])
    expected = np.average(rows["churn"] == pred["prediction"], weights=rows["tenure"])

    result = scoring.score_csv(session, test, experiments=["2"])

    assert result["autofit"] == pytest.approx(expected)
    assert result["tabpfn"] == pytest.approx(expected)
    assert result["experiments"][0]["score"] == pytest.approx(expected)

    rows.loc[0, "tenure"] = np.nan
    rows.to_csv(test, index=False)
    with pytest.raises(ValueError, match="tenure"):
        scoring.score_csv(session, test)
