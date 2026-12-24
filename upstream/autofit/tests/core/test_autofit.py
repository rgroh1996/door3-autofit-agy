"""Tests for autofit.core.autofit."""

from __future__ import annotations

import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from autofit.core import ExtraTablesTransformer
from autofit.core.autofit import Autofit


def test__prepare_data__object_int_labels__recovers_numeric_dtype() -> None:
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([1, 0, 1, 0], dtype=object, name="Target")
    _, y_out, _ = af._prepare_data(X, y)
    assert y_out.dtype == "int64"
    assert af.classes_.tolist() == [0, 1]


def test__prepare_data__unknown_task__raises() -> None:
    af = Autofit(task="survival")
    with pytest.raises(ValueError, match="Unknown task 'survival'"):
        af._prepare_data(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([0, 1]))


def test__prepare_data__string_category_labels__target_matches_agent_dtype() -> None:
    """The retrain target is the one the agent's pipelines were authored against.

    A pipeline step that uses y numerically (e.g. a correlation filter) is
    validated on the int64 labels read back from train.csv, so handing it the
    caller's string labels at retrain time would crash it.
    """
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series(pd.Categorical(["-1", "1", "-1", "1"]), name="appetency")
    _, y_out, _ = af._prepare_data(X, y)
    assert y_out.dtype == "int64"
    # classes_ stays in the caller's label space for predict().
    assert af.classes_.tolist() == ["-1", "1"]


def test__prepare_data__labels_merged_by_csv_parsing__raises() -> None:
    """Labels the codec cannot tell apart must fail loudly, not silently merge.

    "01" and "1" both parse as 1, so train.csv has already lost the
    distinction and no label space can report both classes.
    """
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y = pd.Series(["01", "1", "2"], name="cls")
    with pytest.raises(ValueError, match="collapse onto each other"):
        af._prepare_data(X, y)


def test__prepare_data__integer_named_target_column_in_X__raises_collision() -> None:
    """The collision check compares names as the CSV codec renders them."""
    af = Autofit(task="regression", shuffle=False)
    X = pd.DataFrame({0: [1.0, 2.0], "b": [3.0, 4.0]})
    y = pd.DataFrame({0: [0.1, 0.2], 1: [0.3, 0.4]})
    with pytest.raises(ValueError, match="also appear in X"):
        af._prepare_data(X, y)


def test__prepare_data__table_keys_without_lookup_tables__refused() -> None:
    af = Autofit(task="classification", shuffle=False, table_keys={"orders": "id"})
    X = pd.DataFrame({"id": [1, 2], "a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="'orders', which is not a lookup table"):
        af._prepare_data(X, pd.Series([0, 1], name="y"))


def test__prepare_data__keys_the_csv_codec_reads_as_numbers__accepted() -> None:
    """Both tables are compared as the agent reads them: "001" is 1 in each."""
    af = Autofit(task="classification", shuffle=False, table_keys={"orders": "id"})
    X = pd.DataFrame({"id": ["001", "002"] * 3, "a": range(6)})
    orders = pd.DataFrame({"id": ["001", "001", "002"], "v": [1.0, 2.0, 3.0]})

    X_prepared, _, _ = af._prepare_data(
        {"train": X, "orders": orders}, pd.Series([0, 1] * 3, name="y")
    )

    assert list(X_prepared["id"]) == [1, 2] * 3
    assert list(af.extra_tables_["orders"]["id"]) == [1, 1, 2]


@pytest.mark.parametrize("column_name", [None, np.nan, ""])
def test__prepare_data__unnamed_target_column_in_X__raises_collision(
    column_name: object,
) -> None:
    """Missing headers collide after read_csv renames them to Unnamed columns."""
    af = Autofit(task="regression", shuffle=False)
    X = pd.DataFrame([[1.0, 3.0], [2.0, 4.0]], columns=[column_name, "feature"])
    y = pd.DataFrame([[0.1, 0.3], [0.2, 0.4]], columns=[column_name, "aux"])
    with pytest.raises(ValueError, match="also appear in X"):
        af._prepare_data(X, y)


def test__prepare_data__labels_sorting_differently_as_strings__classes_follow_fit() -> (
    None
):
    """classes_ follows the fitted target's order, not the raw labels' own."""
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series(["10", "2", "2", "10"], name="cls")
    _, y_out, _ = af._prepare_data(X, y)
    assert y_out.tolist() == [10, 2, 2, 10]
    # np.sort on the raw strings would give ["10", "2"], misaligning the
    # predict_proba columns of a model fitted on [2, 10].
    assert af.classes_.tolist() == ["2", "10"]


def test__prepare_data__multi_table__canonicalizes_extras_and_snapshots_dtypes() -> (
    None
):
    """Extra tables go through the CSV codec and their dtypes are snapshotted."""
    af = Autofit(task="regression", shuffle=False)
    X = {
        "primary": pd.DataFrame({"id": [1, 2, 3]}),
        "events": pd.DataFrame(
            {"date": pd.to_datetime(["2020-01-01", "2020-02-01"]), "n": [1, 2]}
        ),
    }
    y = pd.Series([0.1, 0.2, 0.3])
    af._prepare_data(X, y)
    # Datetime column in the extra table is stringified in the stored table...
    assert pd.api.types.is_object_dtype(af.extra_tables_["events"]["date"])
    # ...and its dtypes are recorded for predict-time coercion.
    assert af._extra_fit_dtypes_["events"]["date"] == np.dtype("O")
    # Datetime columns are recorded per table for the agent's program.md.
    assert af.datetime_columns_ == {
        "train.csv": [],
        "events": ["date"],
    }


def test__resolve_predict_input__extra_tables__coerced_to_fit_dtypes() -> None:
    """Predict-time extra tables are coerced to the dtypes captured at fit."""
    af = Autofit.__new__(Autofit)
    af.primary_table_name_ = "primary"
    af._extra_fit_dtypes_ = {"events": {"date": np.dtype("O"), "n": np.dtype("int64")}}
    X = {
        "primary": pd.DataFrame({"id": [1, 2, 3]}),
        "events": pd.DataFrame(
            {"date": pd.to_datetime(["2020-01-01", "2020-02-01"]), "n": [1, 2]}
        ),
    }
    primary, extras = af._resolve_predict_input(X)
    assert list(primary.columns) == ["id"]
    assert extras["events"]["date"].dtype == object
    assert extras["events"]["date"].str[:10].tolist() == ["2020-01-01", "2020-02-01"]


def test__prepare_for_model__fold_column__stripped_before_fit() -> None:
    af = Autofit(task="classification")
    X = pd.DataFrame({"a": [0, 1, 2, 3], "b": [1, 1, 0, 0], "fold": [-1, -1, 0, 0]})
    X_out, _ = af._prepare_for_model(X, pd.Series([0, 1, 0, 1]))
    assert list(X_out.columns) == ["a", "b"]


def test__prepare_data__fold_column__excluded_from_fit_dtypes() -> None:
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "fold": [-1, -1, 0, 0]})
    y = pd.Series([0, 1, 0, 1], name="Target")
    X_out, _, _ = af._prepare_data(X, y)
    assert "fold" in X_out.columns
    assert "fold" not in af._fit_dtypes_


def test__align_to_fit_dtypes__ref_int_dtype_with_nans__degrades_to_float() -> None:
    from autofit.core.autofit import _align_to_fit_dtypes

    X = pd.DataFrame({"a": [1.0, None, 3.0], "b": ["x", "y", "z"]})
    out = _align_to_fit_dtypes(X, {"a": "int64", "b": object}, ())
    assert out["a"].dtype == "float64"
    assert out["a"].isna().sum() == 1


@pytest.mark.parametrize("fit_dtype", ["float64", "int64"])
def test__align_to_fit_dtypes__unseen_string_in_numeric_column__read_as_missing(
    fit_dtype: str,
) -> None:
    from autofit.core.autofit import _align_to_fit_dtypes
    from autofit.core.data import canonical_frame

    X_pred = canonical_frame(pd.DataFrame({"a": ["1", ".b", "3"]}))
    assert X_pred["a"].dtype == object
    out = _align_to_fit_dtypes(X_pred, {"a": fit_dtype}, ())
    assert out["a"].dtype == "float64"
    assert out["a"].isna().tolist() == [False, True, False]


def test__init__defaults__opus_agent() -> None:
    af = Autofit()
    assert af.model == "claude-opus-5-6"


def test__align_to_fit_dtypes__datetime_column_at_predict__matches_fit_dtypes() -> None:
    from autofit.core.autofit import _align_to_fit_dtypes
    from autofit.core.data import canonical_frame

    X_fit = pd.DataFrame({"date": pd.to_datetime(["2015-01-01", "2015-02-02"])})
    fit_dtypes = dict(canonical_frame(X_fit).dtypes)
    X_pred = pd.DataFrame({"date": pd.to_datetime(["2015-03-03"])})
    out = _align_to_fit_dtypes(canonical_frame(X_pred), fit_dtypes, ())
    assert out["date"].dtype == object
    assert out["date"].iloc[0] == "2015-03-03"


def test__predict_alignment__digit_only_slice_of_object_column__stays_strings() -> None:
    """A predict batch of digit-like codes must keep the fit-time string form.

    Without the string pin it parses as int64 and `astype(object)` yields
    python ints, which encoders fitted on strings treat as unseen.
    """
    from autofit.core.autofit import _align_to_fit_dtypes, _object_columns
    from autofit.core.data import canonical_frame

    X_fit = pd.DataFrame({"code": ["12", "34", "abc", "12"]})
    fit_dtypes = dict(canonical_frame(X_fit).dtypes)
    assert fit_dtypes["code"] == np.dtype("O")

    X_pred = pd.DataFrame({"code": ["12", "34"]})
    out = _align_to_fit_dtypes(
        canonical_frame(X_pred, str_cols=_object_columns(fit_dtypes)),
        fit_dtypes,
        (),
    )
    assert out["code"].tolist() == ["12", "34"]


def test__align_to_fit_dtypes__allnull_fit_column__values_forced_to_nan() -> None:
    """A column empty at fit stays all-NaN at predict instead of crashing the cast."""
    from autofit.core.autofit import Autofit, _align_to_fit_dtypes
    from autofit.core.data import canonical_frame

    af = Autofit(task="classification", shuffle=False)
    X_train = pd.DataFrame(
        {"dt": pd.to_datetime([None, None, None, None]), "a": [1.0, 2.0, 3.0, 4.0]}
    )
    af._prepare_data(X_train, pd.Series([0, 1, 0, 1], name="Target"))
    assert af._fit_dtypes_["dt"] == np.dtype("float64")
    assert af._fit_allnull_columns_ == ["dt"]

    X_test = pd.DataFrame({"dt": pd.to_datetime(["2021-05-01"]), "a": [5.0]})
    out = _align_to_fit_dtypes(
        canonical_frame(X_test), af._fit_dtypes_, af._fit_allnull_columns_
    )
    assert out["dt"].dtype == "float64"
    assert out["dt"].isna().all()
    assert out["a"].iloc[0] == 5.0


def test__prepare_data__datetime_column__recorded_and_canonicalized() -> None:
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame(
        {
            "date": pd.to_datetime(["2015-01-01", "2015-02-02", None, "2015-04-04"]),
            "a": [1.0, 2.0, 3.0, 4.0],
        }
    )
    y = pd.Series([0, 1, 0, 1], name="Target")
    X_out, _, _ = af._prepare_data(X, y)
    assert af.datetime_columns_ == {"train.csv": ["date"]}
    assert X_out["date"].dtype == object
    assert X_out["date"].iloc[0] == "2015-01-01"
    assert af._fit_dtypes_["date"] == np.dtype("O")


def test__prepare_data__extension_and_na_strings__match_agent_csv_view() -> None:
    """Fit-time dtypes must equal what the agent sees via the train.csv round trip."""
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame(
        {
            "s": pd.Series(["a", "b", None, "d"], dtype="string"),
            "na": ["NA", "5", "7", "9"],
        }
    )
    y = pd.Series([0, 1, 0, 1], name="Target")
    X_out, _, _ = af._prepare_data(X, y)
    assert X_out["s"].dtype == object
    # Literal "NA" strings resolve to NaN, so the column is numeric — the
    # same modality the agent's CV validated.
    assert X_out["na"].dtype == "float64"
    assert pd.isna(X_out["na"].iloc[0])


def test__prepare_data__string_labels__stay_object() -> None:
    af = Autofit(task="classification", shuffle=False)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series(["yes", "no", "yes", "no"], name="Target")
    _, y_out, _ = af._prepare_data(X, y)
    assert y_out.dtype == object


def test__load_and_retrain__missing_experiments_jsonl__raises(tmp_path: Path) -> None:
    af = Autofit(task="classification")
    X = pd.DataFrame({"a": [1.0, 2.0]})
    y = pd.Series([0, 1])
    with pytest.raises(RuntimeError, match="No experiments.jsonl"):
        af._load_and_retrain(tmp_path, X, y)


def test__load_and_retrain__no_successful_records__raises(tmp_path: Path) -> None:
    af = Autofit(task="classification")
    (tmp_path / "experiments.jsonl").write_text(
        json.dumps({"name": "baseline", "status": "error"}) + "\n"
    )
    X = pd.DataFrame({"a": [1.0, 2.0]})
    y = pd.Series([0, 1])
    with pytest.raises(RuntimeError, match="even the baseline failed"):
        af._load_and_retrain(tmp_path, X, y)


def test__load_and_retrain__best_pipeline_unloadable__raises(tmp_path: Path) -> None:
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(tmp_path / "001_baseline"),
        "metrics": {"score": 0.5},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(
        RuntimeError, match="001_baseline's saved pipeline does not load"
    ):
        af._load_and_retrain(tmp_path, X, y)


def _write_pipeline(exp_dir: Path, pipeline: Pipeline | None = None) -> None:
    exp_dir.mkdir(parents=True)
    if pipeline is None:
        pipeline = Pipeline([("model", DummyClassifier())])
    with open(exp_dir / "pipeline.pkl", "wb") as f:
        cloudpickle.dump(pipeline, f)


def test__load_and_retrain__best_unloadable_others_loadable__no_walk_down(
    tmp_path: Path,
) -> None:
    """A lower-ranked loadable pipeline must not be silently scored instead."""
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    _write_pipeline(tmp_path / "001_baseline")
    records = [
        {
            "name": "baseline",
            "status": "success",
            "dir": str(tmp_path / "001_baseline"),
            "metrics": {"score": 0.5},
        },
        {
            "name": "better_exp",
            "status": "success",
            "dir": str(tmp_path / "002_better_exp"),
            "metrics": {"score": 0.9},
        },
    ]
    (tmp_path / "experiments.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(RuntimeError, match="better_exp"):
        af._load_and_retrain(tmp_path, X, y)


def test__load_and_retrain__ensemble_member_unloadable__raises(
    tmp_path: Path,
) -> None:
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    _write_pipeline(tmp_path / "001_baseline")
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(tmp_path / "001_baseline"),
        "metrics": {"score": 0.5},
        "ensemble": {"weights": {"001_baseline": 0.5, "002_missing": 0.5}},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(
        RuntimeError, match="002_missing's saved pipeline does not load"
    ):
        af._load_and_retrain(tmp_path, X, y)


class _RaisesOnFitTransformer(BaseEstimator, TransformerMixin):
    """Stands in for a member pipeline that trained in CV but fails on refit."""

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> _RaisesOnFitTransformer:
        raise ValueError("cannot refit on full data")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


_CITY_CODES = {"berlin": 0, "munich": 1}


def _encode_city(X: pd.DataFrame) -> pd.DataFrame:
    # Crashes on categories unseen at fit time — a classic agent-written bug.
    X = X.copy()
    X["city"] = X["city"].map(_CITY_CODES).astype(int)
    return X


def test__load_and_retrain__ensemble_member_retrain_fails__raises(
    tmp_path: Path,
) -> None:
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    _write_pipeline(tmp_path / "001_baseline")
    _write_pipeline(
        tmp_path / "002_boom",
        Pipeline([("boom", _RaisesOnFitTransformer()), ("model", DummyClassifier())]),
    )
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(tmp_path / "001_baseline"),
        "metrics": {"score": 0.5},
        "ensemble": {"weights": {"001_baseline": 0.5, "002_boom": 0.5}},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(
        RuntimeError, match="Ensemble pipeline 002_boom failed to retrain"
    ) as excinfo:
        af._load_and_retrain(tmp_path, X, y)
    assert "cannot refit on full data" in str(excinfo.value.__cause__)


def test__experiment_model__member_kept_other_fit_alone(tmp_path: Path) -> None:
    af = Autofit(task="classification", shuffle=False)
    af.metric_, af.session_dir_ = "roc_auc", str(tmp_path)
    for name in ("001_baseline", "002_member"):
        _write_pipeline(tmp_path / name)
    _write_pipeline(
        tmp_path / "003_other",
        Pipeline([("model", DummyClassifier(strategy="constant", constant=1))]),
    )
    records = [
        {"name": "baseline", "metrics": {"score": 0.5}},
        {
            "name": "member",
            "metrics": {"score": 0.9},
            "ensemble": {"weights": {"002_member": 0.5, "001_baseline": 0.5}},
        },
        {"name": "other", "metrics": {"score": 0.6}},
    ]
    names = ("001_baseline", "002_member", "003_other")
    (tmp_path / "experiments.jsonl").write_text(
        "".join(
            json.dumps({**r, "status": "success", "dir": str(tmp_path / n)}) + "\n"
            for r, n in zip(records, names)
        )
    )
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    y = pd.Series([0, 0, 0, 1, 0])
    X_prep, y_prep, af.train_target_ = af._prepare_data(X, y)
    af._load_and_retrain(tmp_path, X_prep, y_prep)

    member = af.experiment_model("001_baseline")
    other = af.experiment_model("003_other", X, y)

    assert set(af.fitted_pipelines_) == {"001_baseline", "002_member"}
    assert af.final_experiments_ == ["002_member", "001_baseline"]
    assert member.final_experiments_ == ["001_baseline"]
    assert member.best_pipeline_ is af.fitted_pipelines_["001_baseline"]
    assert other.fitted_pipelines_ == {"003_other": other.best_pipeline_}
    assert member.ensemble_pipelines_ == other.ensemble_pipelines_ == []
    assert len(af.ensemble_pipelines_) == 2  # the final model stays as it was
    assert other.predict(X).tolist() == [1] * 5
    assert member.predict(X).tolist() == [0] * 5
    with pytest.raises(ValueError, match="needs the training rows"):
        af.experiment_model("003_other")


def test__experiment_model__prediction_leaves_final_transformer_rng_unchanged(
    tmp_path: Path,
) -> None:
    def jitter(X: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        return X + rng.normal(size=X.shape)

    X = pd.DataFrame({"a": [0.0, 1.0] * 10})
    y = X["a"].astype(int).rename("target")
    af = Autofit(task="classification", shuffle=False)
    af.session_dir_ = str(tmp_path)
    X_fit, y_fit, _ = af._prepare_data(X, y)
    noise = FunctionTransformer(jitter, kw_args={"rng": np.random.default_rng(42)})
    tree = DecisionTreeClassifier(max_depth=1, random_state=0)
    af.best_pipeline_ = Pipeline([("noise", noise), ("tree", tree)]).fit(X_fit, y_fit)
    af.fitted_pipelines_ = {"002_noise": af.best_pipeline_}

    member = af.experiment_model("002_noise")

    assert member.best_pipeline_[-1] is af.best_pipeline_[-1]
    np.testing.assert_array_equal(member.predict(X), af.predict(X))


def test__predict__ensemble_member_crashes_on_unseen_test_rows__raises(
    tmp_path: Path,
) -> None:
    """Refit succeeds; predict on test must not silently drop the crashing member."""
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    _write_pipeline(tmp_path / "001_baseline")
    _write_pipeline(
        tmp_path / "002_city_codes",
        Pipeline(
            [
                ("encode", FunctionTransformer(_encode_city)),
                ("model", DummyClassifier()),
            ]
        ),
    )
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(tmp_path / "001_baseline"),
        "metrics": {"score": 0.5},
        "ensemble": {"weights": {"001_baseline": 0.5, "002_city_codes": 0.5}},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    X_train = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "city": ["berlin", "munich", "berlin", "munich"]}
    )
    y = pd.Series([0, 1, 0, 1])

    af._load_and_retrain(tmp_path, X_train, y)
    assert len(af.ensemble_pipelines_) == 2

    af._fit_dtypes_ = dict(X_train.dtypes)
    af._fit_allnull_columns_ = []
    af.classes_ = np.array([0, 1])
    X_test = pd.DataFrame({"a": [1.0], "city": ["paris"]})
    with pytest.raises(ValueError):
        af.predict(X_test)


def _fake_session(session: Path, names: list[str]) -> None:
    import json as _json

    session.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, name in enumerate(names, start=1):
        d = session / f"{i:03d}_{name}"
        d.mkdir()
        (d / "result.json").write_text('{"status": "success"}')
        lines.append(
            _json.dumps(
                {
                    "name": name,
                    "status": "success",
                    "metrics": {"score": 0.5, "score_ensemble": 0.5},
                    "dir": str(d),
                    "ensemble": {"weights": {d.name: 1.0}},
                }
            )
        )
    (session / "experiments.jsonl").write_text("\n".join(lines) + "\n")
    (session / "_budget.json").write_text(
        '{"max_iterations": 20, "metric": "roc_auc", "greater_is_better": true}'
    )


def test__align_to_fit_dtypes__ref_int_dtype_with_fractions__keeps_the_values() -> None:
    from autofit.core.autofit import _align_to_fit_dtypes

    X = pd.DataFrame({"a": [1.5, 2.9], "b": [1.0, 2.0]})
    out = _align_to_fit_dtypes(X, {"a": "int64", "b": "int64"}, ())
    assert out["a"].tolist() == [1.5, 2.9]
    assert out["b"].dtype == "int64"


class _RecordingClassifier(DummyClassifier):
    """Records the columns it is asked to predict on."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.predict_columns_ = list(X.columns)
        return super().predict_proba(X)


def test__predict__fold_column__dropped_before_the_pipeline() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    model = _RecordingClassifier().fit(X, [0, 1, 0, 1])
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    af.use_ensemble = False
    af._fit_dtypes_ = {"a": np.dtype("float64")}
    af._fit_allnull_columns_ = []
    af.classes_ = np.array([0, 1])
    af.best_pipeline_ = Pipeline([("model", model)])

    af.predict(X.assign(fold=[0, 0, 1, 1]))

    assert model.predict_columns_ == ["a"]


class _LookupTotal(ExtraTablesTransformer):
    """Adds each row's value from the lookup table it holds."""

    def build_features(
        self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        totals = extra_tables["lookup"].set_index("id")["val"]
        return X.assign(total=X["id"].map(totals).fillna(0.0))


def test__experiment_model__new_tables_leave_the_final_model_unchanged(
    tmp_path: Path,
) -> None:
    X = pd.DataFrame({"id": [1, 2, 3, 2]})
    y = pd.Series([0, 1, 0, 1])
    lookup = pd.DataFrame({"id": [1, 2, 3], "val": [0.0, 10.0, 0.0]})
    af = Autofit(table_keys={"lookup": "id"})
    af.metric_, af.session_dir_ = "roc_auc", str(tmp_path)
    X_fit, y_fit, af.train_target_ = af._prepare_data({"main": X, "lookup": lookup}, y)
    exp = tmp_path / "002_totals"
    _write_pipeline(
        exp,
        Pipeline(
            [
                ("lookup", _LookupTotal(join_keys=af.table_keys)),
                ("tree", DecisionTreeClassifier(max_depth=1, random_state=0)),
            ]
        ),
    )
    record = {
        "name": "totals",
        "status": "success",
        "dir": str(exp),
        "metrics": {"score": 1.0},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    af._load_and_retrain(tmp_path, X_fit, y_fit)
    member = af.experiment_model(exp.name)
    updated = lookup.assign(val=[10.0, 0.0, 10.0])

    assert member.best_pipeline_[-1] is af.best_pipeline_[-1]
    assert member.predict({"main": X, "lookup": updated}).tolist() == [1, 0, 1, 0]
    assert af.predict(X).tolist() == y.tolist()


def test__load_and_retrain__new_lookup_tables__retrain_builds_features_from_them(
    tmp_path: Path,
) -> None:
    session_tables = {"lookup": pd.DataFrame({"id": [1, 2], "val": [5.0, 7.0]})}
    _write_pipeline(
        tmp_path / "001_baseline",
        Pipeline(
            [
                (
                    "lookup",
                    _LookupTotal(
                        extra_tables=session_tables, join_keys={"lookup": "id"}
                    ),
                ),
                ("model", DummyClassifier()),
            ]
        ),
    )
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(tmp_path / "001_baseline"),
        "metrics": {"score": 0.5},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    af.extra_tables_ = {"lookup": pd.DataFrame({"id": [3, 4], "val": [9.0, 11.0]})}
    X = pd.DataFrame({"id": [3, 4, 3, 4]})

    af._load_and_retrain(tmp_path, X, pd.Series([0, 1, 0, 1]))

    features = af.best_pipeline_[:-1].transform(X)
    assert features["total"].tolist() == [9.0, 11.0, 9.0, 11.0]


def test__load_and_retrain__user_excluded_best__neither_best_nor_member(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = tmp_path / "work" / "experiments_a"
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    _write_pipeline(
        session / "001_baseline",
        Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
    )
    _write_pipeline(
        session / "002_leaky", Pipeline([("model", DummyClassifier(strategy="prior"))])
    )
    records = [
        {
            "name": "baseline",
            "status": "success",
            "dir": str(session / "001_baseline"),
            "metrics": {"score": 0.5},
        },
        {
            "name": "leaky",
            "status": "success",
            "dir": str(session / "002_leaky"),
            "metrics": {"score": 0.99},
            "ensemble": {"weights": {"001_baseline": 0.5, "002_leaky": 0.5}},
        },
    ]
    (session / "experiments.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    steering.write_control(tmp_path / "work", ensemble={"exclude": ["002_leaky"]})
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])

    af._load_and_retrain(session, X, y)

    assert af.best_pipeline_.named_steps["model"].strategy == "most_frequent"
    assert af.ensemble_pipelines_ == []


def test__fit__continue_after_a_used_up_budget__new_round_runs_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.autofit as af_mod
    from autofit.core.evaluate import BudgetExhausted, _check_budget

    session = tmp_path / "experiments_abc"
    _fake_session(session, ["baseline", "idea_a", "idea_b"])
    (tmp_path / "program.md").write_text("session lives in experiments_abc/")
    log = str(session / "experiments.jsonl")
    budget = json.loads((session / "_budget.json").read_text())
    (session / "_budget.json").write_text(json.dumps({**budget, "max_iterations": 3}))
    with pytest.raises(BudgetExhausted, match="budget reached"):
        _check_budget(str(session), log)
    refused: list[str] = []

    def fake_loop(**kwargs: object) -> str:
        # What `evaluate()` checks before the new round's first experiment.
        try:
            _check_budget(str(session), log)
        except BudgetExhausted as e:
            refused.append(str(e))
        return "done"

    monkeypatch.setattr(af_mod, "run_agent_loop", fake_loop)
    monkeypatch.setattr(Autofit, "_load_and_retrain", lambda self, *a: None)
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series([0, 1] * 10, name="y")

    Autofit(
        max_iterations=2,
        metric="roc_auc",
        continue_from=str(tmp_path),
        working_dir=str(tmp_path),
        generate_report=False,
    ).fit(X, y)

    assert refused == []


def test__fit__report_uses_the_resolved_agent_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    session = tmp_path / "experiments_abc"
    _fake_session(session, ["baseline"])
    (tmp_path / "program.md").write_text("session lives in experiments_abc/")
    monkeypatch.setattr(Autofit, "_load_and_retrain", lambda self, *a: None)
    add_text = Mock(return_value=None)
    monkeypatch.setattr("autofit.core.autofit.add_text", add_text)
    af = Autofit(model="fable", max_iterations=0, continue_from=str(tmp_path))

    af.fit(pd.DataFrame({"x": range(20)}), pd.Series([0, 1] * 10, name="y"))

    add_text.assert_called_once_with(session, None, model="claude-fable-5-2")


class _CountsWithUnlabeled(BaseEstimator, TransformerMixin):
    """How often each `a` occurs over the training rows and the rows to predict."""

    def fit(self, X: pd.DataFrame, y: object = None) -> _CountsWithUnlabeled:
        from autofit.core import unlabeled_rows

        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows])
        self.counts_ = both["a"].value_counts()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(n=X["a"].map(self.counts_).fillna(0).to_numpy())


@pytest.mark.parametrize("with_test_set", [True, False])
def test__load_and_retrain__test_set__steps_learn_from_its_rows(
    tmp_path: Path, with_test_set: bool
) -> None:
    _write_pipeline(
        tmp_path / "001_baseline",
        Pipeline([("n", _CountsWithUnlabeled()), ("model", DummyClassifier())]),
    )
    record = {
        "name": "baseline",
        "status": "success",
        "dir": str(tmp_path / "001_baseline"),
        "metrics": {"score": 0.5},
    }
    (tmp_path / "experiments.jsonl").write_text(json.dumps(record) + "\n")
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    af.unlabeled_ = pd.DataFrame({"a": [1, 1, 1]}) if with_test_set else None
    X = pd.DataFrame({"a": [1, 2, 1, 2]})

    af._load_and_retrain(tmp_path, X, pd.Series([0, 1, 0, 1]))

    features = af.best_pipeline_[:-1].transform(pd.DataFrame({"a": [1, 2]}))
    # Two training rows with a = 1, and three test rows when there is a test set.
    assert features["n"].tolist() == ([5.0, 2.0] if with_test_set else [2.0, 2.0])


def test__load_and_retrain__user_chose_single_model__best_alone_no_members(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = tmp_path / "work" / "experiments_a"
    af = Autofit(task="classification")
    af.metric_ = "roc_auc"
    _write_pipeline(
        session / "001_baseline",
        Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
    )
    _write_pipeline(
        session / "002_best", Pipeline([("model", DummyClassifier(strategy="prior"))])
    )
    records = [
        {
            "name": "baseline",
            "status": "success",
            "dir": str(session / "001_baseline"),
            "metrics": {"score": 0.5},
        },
        {
            "name": "best",
            "status": "success",
            "dir": str(session / "002_best"),
            "metrics": {"score": 0.8},
            "ensemble": {"weights": {"001_baseline": 0.5, "002_best": 0.5}},
        },
    ]
    (session / "experiments.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    steering.write_control(tmp_path / "work", ensemble={"single": True})
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])

    af._load_and_retrain(session, X, y)

    final = json.loads((session / "final_model.json").read_text())
    assert af.best_pipeline_.named_steps["model"].strategy == "prior"
    assert af.ensemble_pipelines_ == []
    assert final["best"] == "002_best" and final["weights"] is None
