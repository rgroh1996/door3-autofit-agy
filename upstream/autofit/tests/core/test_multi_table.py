"""Smoke tests for multi-table support and custom metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

# ---------------------------------------------------------------------------
# ExtraTablesTransformer
# ---------------------------------------------------------------------------


class TestExtraTablesTransformer:
    def test_import(self) -> None:
        from autofit.core.transforms import ExtraTablesTransformer

        assert ExtraTablesTransformer is not None

    def test_subclass_build_features(self) -> None:
        from autofit.core.transforms import ExtraTablesTransformer

        class SumFeatures(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                lookup = extra_tables["lookup"]
                agg = lookup.groupby("id").agg(total=("val", "sum")).reset_index()
                return X.merge(agg, on="id", how="left").fillna(0)

        primary = pd.DataFrame({"id": [1, 2, 3], "feat": [10, 20, 30]})
        lookup = pd.DataFrame({"id": [1, 1, 2], "val": [5, 3, 7]})

        t = SumFeatures(extra_tables={"lookup": lookup}, join_keys={"lookup": "id"})
        t.fit(primary)
        result = t.transform(primary)

        assert "total" in result.columns
        assert result.loc[result["id"] == 1, "total"].iloc[0] == 8
        assert result.loc[result["id"] == 2, "total"].iloc[0] == 7
        assert result.loc[result["id"] == 3, "total"].iloc[0] == 0  # no match

    def test_survives_sklearn_clone(self) -> None:
        from autofit.core.transforms import ExtraTablesTransformer

        class Passthrough(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                return X

        lookup = pd.DataFrame({"id": [1], "v": [2]})
        t = Passthrough(extra_tables={"lookup": lookup}, join_keys={})
        cloned = clone(t)
        # clone() recreates from get_params — extra_tables should survive
        assert "lookup" in cloned.extra_tables
        assert len(cloned.extra_tables["lookup"]) == 1

    def test_column_alignment(self) -> None:
        """Transform should reindex to fit() columns even if data changes."""
        from autofit.core.transforms import ExtraTablesTransformer

        class CatFeatures(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                lookup = extra_tables["lookup"]
                agg = lookup.groupby("id").agg(total=("val", "sum")).reset_index()
                return X.merge(agg, on="id", how="left").fillna(0)

        train_X = pd.DataFrame({"id": [1, 2], "f": [10, 20]})
        train_lookup = pd.DataFrame({"id": [1, 2], "val": [5, 7]})

        t = CatFeatures(
            extra_tables={"lookup": train_lookup}, join_keys={"lookup": "id"}
        )
        t.fit(train_X)

        # At transform time, different data but same columns expected
        test_X = pd.DataFrame({"id": [3], "f": [30]})
        test_lookup = pd.DataFrame({"id": [3], "val": [9]})
        t.update_tables({"lookup": test_lookup})
        result = t.transform(test_X)

        assert list(result.columns) == t.columns_

    def test_update_tables(self) -> None:
        from autofit.core.transforms import ExtraTablesTransformer

        class Noop(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                return X

        t = Noop(extra_tables={"a": pd.DataFrame({"x": [1]})}, join_keys={})
        new_tables = {"a": pd.DataFrame({"x": [2, 3]})}
        t.update_tables(new_tables)
        assert len(t.extra_tables["a"]) == 2

    def test_keyed_table__fit__sees_only_the_rows_of_its_keys(self) -> None:
        from autofit.core.transforms import ExtraTablesTransformer

        class Peek(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                self.seen_ = extra_tables
                return X

        primary = pd.DataFrame({"customer": [1, 2], "feat": [10, 20]})
        orders = pd.DataFrame({"customer": [1, 2, 3, 4], "val": [5, 6, 7, 8]})

        t = Peek(extra_tables={"orders": orders}, join_keys={"orders": "customer"})
        t.fit(primary)

        assert sorted(t.seen_["orders"]["customer"]) == [1, 2]

    def test_table_without_key__shares_columns__arrives_whole(self) -> None:
        """Without a join key no table is cut, whatever columns it shares with X."""
        import warnings

        from autofit.core.transforms import ExtraTablesTransformer

        class Peek(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                self.seen_ = extra_tables
                return X

        primary = pd.DataFrame({"age": [30, 40], "ID": [1, 2]})
        original = pd.DataFrame({"age": [30, 50, 60], "ID": [1, 2, 3]})

        t = Peek(extra_tables={"original": original}, join_keys={})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            t.fit(primary)

        assert len(t.seen_["original"]) == 3

    def test_reference_table__transform_in_halves__same_features(self) -> None:
        """Features learned from a reference table do not depend on the batch."""
        from autofit.core.transforms import ExtraTablesTransformer

        class RoleRate(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                ref = extra_tables["original"]
                rate = ref.groupby("role")["left"].mean()
                return pd.DataFrame({"rate": X["role"].map(rate)}, index=X.index)

        rng = np.random.default_rng(0)
        roles = np.array(["a", "b", "c"])
        X = pd.DataFrame(
            {"age": rng.integers(20, 60, 40), "role": rng.choice(roles, 40)}
        )
        original = pd.DataFrame(
            {
                "age": rng.integers(20, 60, 200),
                "role": rng.choice(roles, 200),
                "left": rng.integers(0, 2, 200),
            }
        )

        t = RoleRate(extra_tables={"original": original}, join_keys={}).fit(X)
        whole = t.transform(X)
        halves = pd.concat([t.transform(X.iloc[:20]), t.transform(X.iloc[20:])])

        pd.testing.assert_frame_equal(whole, halves)

    def test_join_key_missing_from_table__raises(self) -> None:
        from autofit.core.transforms import ExtraTablesTransformer

        class Noop(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                return X

        primary = pd.DataFrame({"customer": [1, 2]})
        orders = pd.DataFrame({"client": [1, 2]})

        t = Noop(extra_tables={"orders": orders}, join_keys={"orders": "customer"})
        with pytest.raises(KeyError, match="not a column of table 'orders'"):
            t.fit(primary)
        # Left out, the keys fail at once rather than pass a keyed table whole.
        with pytest.raises(TypeError, match="join_keys"):
            Noop(extra_tables={"orders": orders})

    def test_none_extra_tables(self) -> None:
        """extra_tables=None should behave like an empty dict."""
        from autofit.core.transforms import ExtraTablesTransformer

        class Noop(ExtraTablesTransformer):
            def build_features(
                self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
            ) -> pd.DataFrame:
                return X

        t = Noop(join_keys=None)
        primary = pd.DataFrame({"a": [1, 2]})
        t.fit(primary)
        result = t.transform(primary)
        assert list(result.columns) == ["a"]
        # extra_tables should be stored as-is (None) per sklearn convention
        assert t.extra_tables is None
        cloned = clone(t)
        assert cloned.extra_tables is None


# ---------------------------------------------------------------------------
# load_data multi-target
# ---------------------------------------------------------------------------


class TestLoadDataMultiTarget:
    def test_single_target(self, tmp_path: Path) -> None:
        from autofit.core.data import load_data

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "target": [0, 1]})
        path = str(tmp_path / "data.csv")
        df.to_csv(path, index=False)

        X, y = load_data(path, target="target")
        assert isinstance(y, pd.Series)
        assert list(X.columns) == ["a", "b"]

    def test_multi_target(self, tmp_path: Path) -> None:
        from autofit.core.data import load_data

        df = pd.DataFrame({"a": [1, 2], "time": [3.0, 4.0], "event": [1, 0]})
        path = str(tmp_path / "data.csv")
        df.to_csv(path, index=False)

        X, y = load_data(path, target=["time", "event"])
        assert isinstance(y, pd.DataFrame)
        assert list(y.columns) == ["time", "event"]
        assert list(X.columns) == ["a"]

    def test_parquet_format(self, tmp_path: Path) -> None:
        pytest.importorskip("pyarrow")
        from autofit.core.data import load_data

        df = pd.DataFrame({"a": [1, 2], "target": [0, 1]})
        path = str(tmp_path / "data.parquet")
        df.to_parquet(path, index=False)

        X, y = load_data(path, target="target")
        assert len(X) == 2


# ---------------------------------------------------------------------------
# Custom metric resolution
# ---------------------------------------------------------------------------


class TestCustomMetrics:
    def test_resolve_builtin_metric(self) -> None:
        from autofit.core.evaluate import _resolve_metric

        fn, lower = _resolve_metric("rmse", None)
        assert lower is True
        assert callable(fn)

    def test_resolve_builtin_higher_is_better(self) -> None:
        from autofit.core.evaluate import _resolve_metric

        fn, lower = _resolve_metric("roc_auc", None)
        assert lower is False

    def test_resolve_unknown_metric_raises(self) -> None:
        from autofit.core.evaluate import _resolve_metric

        with pytest.raises(ValueError, match="Unknown metric"):
            _resolve_metric("nonexistent_metric", None)

    def test_call_metric_without_y_train(self) -> None:
        from autofit.core.evaluate import _call_metric

        def my_metric(y_true: object, y_pred: object, y_proba: object) -> float:
            return 42.0

        result = _call_metric(my_metric, [1], [1], None)
        assert result == 42.0

    def test_call_metric_with_y_train(self) -> None:
        from autofit.core.evaluate import _call_metric

        def my_metric(
            y_true: object,
            y_pred: object,
            y_proba: object,
            *,
            y_train: object = None,
        ) -> int:
            return len(y_train) if y_train is not None else -1

        result = _call_metric(my_metric, [1], [1], None, y_train=[1, 2, 3])
        assert result == 3

    def test_serialize_and_load_custom_metric(self, tmp_path: Path) -> None:
        import cloudpickle

        from autofit.core.evaluate import load_custom_metric

        def my_metric(y_true: object, y_pred: object, y_proba: object) -> float:
            return 0.5

        bundle = {"fn": my_metric, "name": "test_metric", "greater_is_better": False}
        path = str(tmp_path / "metric.pkl")
        with open(path, "wb") as f:
            cloudpickle.dump(bundle, f)

        metric = load_custom_metric(path)
        assert metric.name == "test_metric"
        assert metric.greater_is_better is False
        assert metric.fn([0], [0], None) == 0.5


# ---------------------------------------------------------------------------
# Autofit._split_primary_and_extras
# ---------------------------------------------------------------------------


class TestSplitPrimaryAndExtras:
    def test_identifies_primary_by_y_length(self) -> None:
        from autofit.core.autofit import Autofit

        tables = {
            "patients": pd.DataFrame({"id": [1, 2, 3]}),
            "labs": pd.DataFrame({"id": [1, 1, 2, 2, 3], "val": range(5)}),
        }
        y = pd.Series([0, 1, 0])  # length 3 matches patients

        primary, extras, name = Autofit._split_primary_and_extras(tables, y)
        assert name == "patients"
        assert len(primary) == 3
        assert "labs" in extras

    def test_explicit_primary_name(self) -> None:
        from autofit.core.autofit import Autofit

        tables = {
            "a": pd.DataFrame({"x": [1, 2]}),
            "b": pd.DataFrame({"x": [3, 4]}),
        }
        y = pd.Series([0, 1])

        primary, extras, name = Autofit._split_primary_and_extras(
            tables, y, primary_name="b"
        )
        assert name == "b"
        assert "a" in extras

    def test_fallback_shortest_table(self) -> None:
        from autofit.core.autofit import Autofit

        tables = {
            "small": pd.DataFrame({"x": [1]}),
            "big": pd.DataFrame({"x": [1, 2, 3, 4, 5]}),
        }
        # y length doesn't match any table
        y = pd.Series([0, 1, 0, 1, 0, 1, 0])

        primary, extras, name = Autofit._split_primary_and_extras(tables, y)
        assert name == "small"


# ---------------------------------------------------------------------------
# Autofit._resolve_predict_input
# ---------------------------------------------------------------------------


class TestResolvePredictInput:
    def test_dataframe_input(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit()
        X, extras = af._resolve_predict_input(pd.DataFrame({"a": [1, 2]}))
        assert isinstance(X, pd.DataFrame)
        assert extras == {}

    def test_dict_input(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit()
        af.primary_table_name_ = "main"

        tables = {
            "main": pd.DataFrame({"id": [1, 2]}),
            "lookup": pd.DataFrame({"id": [1, 1, 2], "v": [3, 4, 5]}),
        }
        X, extras = af._resolve_predict_input(tables)
        assert len(X) == 2
        assert "lookup" in extras


# ---------------------------------------------------------------------------
# Autofit._prepare_for_model
# ---------------------------------------------------------------------------


class TestPrepareForModel:
    def test_single_column_y_passthrough(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification")
        X = pd.DataFrame({"a": [1, 2]})
        y = pd.Series([0, 1])
        X_out, y_out = af._prepare_for_model(X, y)
        assert isinstance(y_out, pd.Series)

    def test_multi_column_y_extracts_first(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="regression")
        X = pd.DataFrame({"a": [1, 2]})
        y = pd.DataFrame({"time": [1.0, 2.0], "event": [1, 0]})
        X_out, y_out = af._prepare_for_model(X, y)
        assert isinstance(y_out, pd.Series)


# ---------------------------------------------------------------------------
# Autofit._resolve_metric_config
# ---------------------------------------------------------------------------


class TestResolveMetricConfig:
    def test_none_defaults_to_roc_auc_binary(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification", metric=None)
        name, info = af._resolve_metric_config(pd.Series([0, 1, 0, 1]))
        assert name == "roc_auc"
        assert info is None

    def test_none_defaults_to_log_loss_multiclass(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification", metric=None)
        name, _ = af._resolve_metric_config(pd.Series([0, 1, 2, 0, 1, 2]))
        assert name == "log_loss"

    def test_none_defaults_to_rmse_regression(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="regression", metric=None)
        name, _ = af._resolve_metric_config(pd.Series([1.0, 2.0]))
        assert name == "rmse"

    def test_callable_metric(self) -> None:
        from autofit.core.autofit import Autofit

        def my_fn(y_true: object, y_pred: object, y_proba: object) -> float:
            return float(np.mean(np.asarray(y_true) != np.asarray(y_pred)))

        af = Autofit(metric=my_fn, metric_name="my_metric", greater_is_better=False)
        name, info = af._resolve_metric_config(pd.Series([0, 1, 1]))
        assert name == "my_metric"
        assert info["greater_is_better"] is False

    def test_string_metric_passthrough(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(metric="mae")
        name, _ = af._resolve_metric_config(pd.Series([1.0]))
        assert name == "mae"


# ---------------------------------------------------------------------------
# Autofit input validation
# ---------------------------------------------------------------------------


class TestInputValidation:
    def test_fit_rejects_numpy_X(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification")
        with pytest.raises(TypeError, match="pandas DataFrame"):
            af.fit(np.array([[1, 2], [3, 4]]), pd.Series([0, 1]))

    def test_fit_rejects_numpy_y(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification")
        with pytest.raises(TypeError, match="pandas Series or DataFrame"):
            af.fit(pd.DataFrame({"a": [1, 2]}), np.array([0, 1]))

    def test_fit_rejects_list_X(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification")
        with pytest.raises(TypeError, match="pandas DataFrame"):
            af.fit([[1, 2], [3, 4]], pd.Series([0, 1]))

    def test_fit_rejects_dict_with_numpy_value(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification")
        bad_input = {"main": np.array([[1, 2], [3, 4]])}
        with pytest.raises(TypeError, match="pandas DataFrame"):
            af.fit(bad_input, pd.Series([0, 1]))

    def test_predict_rejects_numpy(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="regression")
        af._fit_dtypes_ = {"a": np.dtype("int64")}
        with pytest.raises(TypeError, match="pandas DataFrame"):
            af.predict(np.array([[1], [2]]))

    def test_predict_proba_rejects_numpy(self) -> None:
        from autofit.core.autofit import Autofit

        af = Autofit(task="classification")
        af._fit_dtypes_ = {"a": np.dtype("int64")}
        af.classes_ = np.array([0, 1])
        with pytest.raises(TypeError, match="pandas DataFrame"):
            af.predict_proba(np.array([[1], [2]]))


# ---------------------------------------------------------------------------
# Greedy ensemble with lower_is_better + y_train
# ---------------------------------------------------------------------------


class TestGreedyEnsembleParams:
    def test_accepts_lower_is_better_and_y_train(self) -> None:
        """`greedy_ensemble` accepts `lower_is_better` and `y_train`."""
        from autofit.core.ensemble import greedy_ensemble

        # Should return None (no candidates) but not raise
        result = greedy_ensemble(
            lambda y, p, pr: 0.0,
            pd.Series([0, 1]),
            experiments_dir="/nonexistent",
            task="regression",
            metric="rmse",
            lower_is_better=True,
            y_train=pd.Series([0, 1]),
        )
        assert result is None
