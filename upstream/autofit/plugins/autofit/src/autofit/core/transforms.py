"""Reusable transformer base classes for Autofit pipelines."""

from __future__ import annotations

import warnings

import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin


class ExtraTablesTransformer(BaseEstimator, TransformerMixin):
    """Base class for Pipeline transformers that use extra lookup tables.

    Subclass this and override `build_features` to implement your
    feature engineering. Extra tables are stored as an init parameter so
    they survive `sklearn.clone()` during cross-validation and
    serialization for deployment.

    Column alignment is automatic: `fit()` records the output columns,
    and `transform()` reindexes to match — so train/test feature sets
    are always consistent even when the lookup data differs.

    At predict time, call `update_tables` to swap in test-time
    lookup data before running `pipeline.predict()`.

    A table with a key in `join_keys` reaches `build_features` cut down to the
    rows whose key is among the rows of `X`, so `fit()` on the training rows
    never sees the rows of other entities (a fold's validation rows, the rows
    to predict). A table without one is reference data, such as the original
    dataset a synthetic table was made from, and is passed whole. The subclass
    does the join itself.

    Args:
        extra_tables: Lookup tables keyed by name.
        join_keys: For each table that joins to the rows by a key, the column
            it joins on, which `X` and the table both have; `{}` when none
            does. Required, so that leaving it out fails instead of passing a
            keyed table whole (`train.py` defines `join_keys` for the session).
    """

    def __init__(
        self,
        extra_tables: dict[str, pd.DataFrame] | None = None,
        *,
        join_keys: dict[str, str] | None,
    ) -> None:
        """Store init args unchanged so `sklearn.clone` / `get_params` round-trip."""
        self.extra_tables = extra_tables
        self.join_keys = join_keys

    def _get_tables(self) -> dict[str, pd.DataFrame]:
        return self.extra_tables if self.extra_tables is not None else {}

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> ExtraTablesTransformer:
        """Build features on filtered extra tables and record output columns."""
        X = pd.DataFrame(X)
        filtered = self._filter_tables(X, self._get_tables())
        result = self.build_features(X, filtered)
        self.columns_ = list(result.columns)
        return self

    def transform(self, X: ArrayLike) -> pd.DataFrame:
        """Build features for `X` and realign columns to match `fit()`."""
        X = pd.DataFrame(X)
        filtered = self._filter_tables(X, self._get_tables())
        result = self.build_features(X, filtered)
        result_cols = set(result.columns)
        fit_cols = set(self.columns_)
        missing = fit_cols - result_cols
        extra = result_cols - fit_cols
        if missing or extra:
            warnings.warn(
                f"Column mismatch: {len(missing)} missing, {len(extra)} extra "
                f"vs. fit(). Realigning with fill_value=0.",
                UserWarning,
                stacklevel=2,
            )
        return result.reindex(columns=self.columns_, fill_value=0)

    def build_features(
        self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Override this to implement feature engineering."""
        raise NotImplementedError("Subclass must implement build_features()")

    def update_tables(self, extra_tables: dict[str, pd.DataFrame]) -> None:
        """Swap in new lookup tables (e.g. for prediction on new data)."""
        self.extra_tables = extra_tables

    def _filter_tables(
        self,
        X: pd.DataFrame,
        tables: dict[str, pd.DataFrame],
    ) -> dict[str, pd.DataFrame]:
        """Each keyed table cut to the rows whose key appears in X; others whole."""
        keys = self.join_keys or {}
        filtered = {}
        for name, tbl in tables.items():
            key = keys.get(name)
            if key is None:
                filtered[name] = tbl
                continue
            for frame, what in ((X, "the rows"), (tbl, f"table {name!r}")):
                if key not in frame.columns:
                    raise KeyError(f"join key {key!r} is not a column of {what}")
            filtered[name] = tbl[tbl[key].isin(set(X[key]))]
        return filtered
