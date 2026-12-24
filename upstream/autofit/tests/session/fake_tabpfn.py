"""TabPFN replaced by a local sklearn model, so a whole session runs without the API.

Tests install it in their own process with `install_fake_tabpfn()`; host processes
they start get it from `startup/sitecustomize.py` (see `session_helpers.fake_env`).

With $FAKE_TABPFN_REFUSE_AFTER ("<n>,<count file>"), every prediction after the
first n, counted across processes in the file, is refused for the account's token
limit, as `_call_with_retry` raises it. $FAKE_TABPFN_DELAY (seconds) slows each
prediction, so a run outlasts the host's look at the session's files.
"""

from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)


def _refuse_past_the_limit() -> None:
    time.sleep(float(os.environ.get("FAKE_TABPFN_DELAY") or 0))
    spec = os.environ.get("FAKE_TABPFN_REFUSE_AFTER")
    if not spec:
        return
    allowed, count_file = spec.split(",", 1)
    with open(count_file, "a") as f:
        f.write(".")
    if os.path.getsize(count_file) > int(allowed):
        from autofit.core.models import UsageLimitReached

        raise UsageLimitReached(
            "the TabPFN API's token limit is used up: Daily usage limit reached. "
            "Your daily limit is 5000000 tokens. Resets at 2026-11-28 00:00:00 UTC"
        )


def _numeric(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    df = pd.DataFrame(X).copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes.replace(-1, np.nan)
    return df.to_numpy(dtype=float)


class _FakeTabPFNBase(BaseEstimator):
    # Same constructor surface as get_model() fills in, so clone() works.
    def __init__(
        self,
        n_estimators: int = 4,
        random_state: int | None = None,
        softmax_temperature: float = 1.0,
        average_before_softmax: bool = True,
        model_path: str | None = None,
        paper_version: bool = False,
        ignore_pretraining_limits: bool = False,
        inference_config: dict | None = None,
        categorical_features: list | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.softmax_temperature = softmax_temperature
        self.average_before_softmax = average_before_softmax
        self.model_path = model_path
        self.paper_version = paper_version
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.inference_config = inference_config
        self.categorical_features = categorical_features


class FakeTabPFNClassifier(ClassifierMixin, _FakeTabPFNBase):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> FakeTabPFNClassifier:
        self.model_ = HistGradientBoostingClassifier(max_iter=30, random_state=0)
        self.model_.fit(_numeric(X), y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        _refuse_past_the_limit()
        return self.model_.predict_proba(_numeric(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(_numeric(X))


class FakeTabPFNRegressor(RegressorMixin, _FakeTabPFNBase):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> FakeTabPFNRegressor:
        self.model_ = HistGradientBoostingRegressor(max_iter=30, random_state=0)
        self.model_.fit(_numeric(X), y)
        return self

    def predict(self, X: pd.DataFrame, output_type: str = "mean") -> np.ndarray:
        return self.model_.predict(_numeric(X))


def install_fake_tabpfn() -> None:
    """Serve the "tabpfn" and "tabpfn-regressor" models from this module."""
    from autofit.core import models

    models.MODEL_REGISTRY["tabpfn"] = FakeTabPFNClassifier
    models.MODEL_REGISTRY["tabpfn-regressor"] = FakeTabPFNRegressor


def install_fake_usage() -> None:
    """With $FAKE_TABPFN_TOKENS ("<per experiment>,<left>"), the API's token budget.

    Each question about what is left answers one experiment's tokens fewer than
    the one before, as if an experiment ran in between: the start sees all of it.
    """
    spec = os.environ.get("FAKE_TABPFN_TOKENS")
    if not spec:
        return
    from autofit.core import usage

    per, left = (int(v) for v in spec.split(","))
    asked = itertools.count()
    usage.experiment_tokens = lambda *args, **kwargs: per
    usage.tokens_left = lambda: usage.TokensLeft(
        max(0, left - per * next(asked)), "daily", "2026-11-28 00:00:00 UTC"
    )
