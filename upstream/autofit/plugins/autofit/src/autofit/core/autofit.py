"""Autofit — sklearn-compatible AutoML estimator powered by a coding agent."""

from __future__ import annotations

import contextvars
import copy
import json
import shutil
import tempfile
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cloudpickle
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import Pipeline

from autofit import hooks, settings
from autofit.core import pickling
from autofit.core.agent import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    effort_level,
    model_id,
    run_agent_loop,
)
from autofit.core.data import canonical_frame, canonical_target
from autofit.core.evaluate import (
    CustomMetric,
    _extract_fold_column,
    _validate_task,
    check_custom_metric,
    class_labels,
    compute_session_ensemble,
    file_sha256,
    fit_final_postprocess,
    fit_workers,
    load_custom_metric,
    predict_workers,
    session_metric,
    session_postprocess,
    transform_steps,
)
from autofit.core.metrics import REGRESSION_OUTPUT_TYPE
from autofit.core.postprocess import check_postprocess, grades
from autofit.core.prompt import check_table_keys, setup_working_directory
from autofit.core.report import add_text, save_report
from autofit.core.unlabeled import providing
from autofit.records import FINAL_MODEL_FILE, read_budget
from autofit.records import greater_is_better as greater_is_better_of
from autofit.steering import ensemble_control, model_controls, single_model

Features = pd.DataFrame | dict[str, pd.DataFrame]
Target = pd.Series | pd.DataFrame

# Called with (members done, members) as the final ensemble's members finish
# predicting; `control.predict` sets it so `use.json` shows the progress.
PREDICT_PROGRESS: contextvars.ContextVar[Callable[[int, int], None] | None] = (
    contextvars.ContextVar("PREDICT_PROGRESS", default=None)
)


def _importable(session_dir: Path) -> None:
    """Put the session and working dirs on sys.path, for agent-written helpers.

    A pipeline's pickle can refer to modules the agent wrote there.
    """
    import sys

    for p in [str(session_dir), str(session_dir.parent)]:
        if p not in sys.path:
            sys.path.insert(0, p)


def _require_dataframe(X: object) -> None:
    """Validate that X is a pandas DataFrame, or a dict of DataFrames.

    Autofit requires labeled columns so the agent can reason about features
    by name; raw numpy arrays carry no column metadata and are rejected.
    """
    if isinstance(X, pd.DataFrame):
        return
    if isinstance(X, dict):
        for name, table in X.items():
            if not isinstance(table, pd.DataFrame):
                raise TypeError(
                    f"Autofit requires a pandas DataFrame; got "
                    f"{type(table).__name__} for table {name!r}. "
                    "Wrap your data with pd.DataFrame(...) before passing."
                )
        return
    raise TypeError(
        f"Autofit requires a pandas DataFrame (or dict of DataFrames); "
        f"got {type(X).__name__}. "
        "Wrap your data with pd.DataFrame(...) before passing."
    )


def _require_series_or_frame(y: object) -> None:
    """Validate that y is a pandas Series or DataFrame."""
    if not isinstance(y, (pd.Series, pd.DataFrame)):
        raise TypeError(
            f"Autofit requires a pandas Series or DataFrame for y; "
            f"got {type(y).__name__}. "
            "Wrap your target with pd.Series(...) before passing."
        )


def _replace_inf(X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Replace ±inf with NaN, preserving the input container type."""
    if isinstance(X, pd.DataFrame):
        return X.replace([np.inf, -np.inf], np.nan)
    arr = np.asarray(X)
    if np.issubdtype(arr.dtype, np.floating):
        return np.where(np.isinf(arr), np.nan, arr)
    return arr


def _align_to_fit_dtypes(
    X: pd.DataFrame, ref_dtypes: dict, allnull_cols: Collection[str]
) -> pd.DataFrame:
    """Cast a canonical frame's columns to the dtypes captured at fit time.

    Guarantees fit/predict consistency when the predict-time data would
    parse to a different dtype (e.g. an all-int test slice of a float
    column). Returns a copy — does not mutate the input.
    """
    X = X.copy()
    for col, dtype in ref_dtypes.items():
        if col not in X.columns:
            continue
        # A column with no values at fit was seen by the pipeline as all-NaN
        # float64 (read_csv infers empty columns as float), so any
        # predict-time value is unseen by definition — e.g. date strings
        # that cannot cast to float. Reproduce the fit representation.
        if col in allnull_cols:
            X[col] = pd.Series(np.nan, index=X.index, dtype=dtype)
            continue
        if X[col].dtype == dtype:
            continue
        # A string in a column that was numeric at fit is read as missing, so one
        # unexpected value does not fail the whole predict.
        if np.dtype(dtype).kind in "iuf" and X[col].dtype == object:
            numeric = pd.to_numeric(X[col], errors="coerce")
            n_coerced = int((numeric.isna() & X[col].notna()).sum())
            if n_coerced:
                print(
                    f"[Autofit] {n_coerced} non-numeric values in numeric column "
                    f"{col!r} read as missing at predict"
                )
            X[col] = numeric
        # A column read as integers at fit time may carry NaNs or fractions
        # here (e.g. test rows); an int cast would raise or truncate them, so
        # degrade to float64.
        if pd.api.types.is_integer_dtype(dtype) and not _whole_numbers(X[col]):
            dtype = "float64"
        X[col] = X[col].astype(dtype)
    return X


def _whole_numbers(values: pd.Series) -> bool:
    """Whether `values` cast to an integer dtype without losing any of them."""
    if values.isna().any():
        return False
    if not pd.api.types.is_float_dtype(values):
        return True
    return bool(np.isfinite(values).all() and (values == np.floor(values)).all())


def _object_columns(ref_dtypes: dict) -> list[str]:
    """Fit-time object columns, pinned to string parsing at predict."""
    return [col for col, dtype in ref_dtypes.items() if dtype == np.dtype("O")]


def _allnull_columns(X: pd.DataFrame) -> list[str]:
    """Names of columns with no values at all (see `_align_to_fit_dtypes`)."""
    return [str(col) for col in X.columns if X[col].isna().all()]


def _classes_in_fit_order(y_raw: Target, y_canonical: Target) -> np.ndarray:
    """Caller-space class labels, ordered by the canonical target's sort order.

    Pipelines are fitted on the canonical target, so their predict_proba
    columns follow its sort order, which need not agree with the raw labels'
    own (as strings, "10" sorts before "2"; as ints it does not). Returning
    the caller's labels in the canonical order keeps classes_ — and with it
    predict() and the OOF artifact's class labels — aligned with the columns.

    Raises when the codec maps distinct labels onto the same value (e.g. "01"
    and "1" both parse as 1), which no label space can represent: the CSV the
    agent trains on has already merged them.
    """
    if isinstance(y_raw, pd.DataFrame):
        y_raw, y_canonical = y_raw.iloc[:, 0], y_canonical.iloc[:, 0]
    pairs = pd.DataFrame({"canonical": y_canonical.to_numpy(), "raw": y_raw.to_numpy()})
    pairs = pairs.drop_duplicates().sort_values("canonical", kind="stable")

    merged = pairs[pairs.duplicated("canonical", keep=False)]
    if not merged.empty:
        groups = [
            f"{sorted(g['raw'].astype(str))} -> {value!r}"
            for value, g in merged.groupby("canonical", dropna=False)
        ]
        raise ValueError(
            "Class labels collapse onto each other when parsed as CSV, so "
            "they cannot be told apart: " + "; ".join(groups) + ". Rename the "
            "affected classes to values that survive the round trip."
        )
    return pairs["raw"].to_numpy()


def _datetime_columns(X: pd.DataFrame) -> list[str]:
    """Names of datetime-like columns, which serialize as strings in the CSV."""
    return [
        str(col)
        for col in X.columns
        if pd.api.types.is_datetime64_any_dtype(X[col])
        or pd.api.types.is_timedelta64_dtype(X[col])
        or isinstance(X[col].dtype, pd.PeriodDtype)
    ]


class Autofit(BaseEstimator):
    """AutoML estimator that uses a coding agent to find the best pipeline.

    During `fit()`, sets up a working directory, invokes the agent to
    run multiple experiments (feature engineering, hyperparameter tuning),
    then selects the best single model or ensemble and retrains on the full
    training data.

    Supports single-table data (DataFrame X, Series y) and multi-table data
    (dict-of-DataFrames X).  For multi-table workflows, the agent writes
    feature engineering code using `ExtraTablesTransformer`.

    Pipelines and callable metrics are saved with cloudpickle. A saved
    pipeline holds code the agent wrote, and loading it runs that code, so
    only continue from or predict with sessions you created yourself.

    Args:
        max_iterations: Number of experiments the agent should run.
        task: `"classification"` or `"regression"`.
        metric: Metric to optimize. A string names a built-in metric. A callable
            must accept `(y_true, y_pred, y_proba)` and optionally `y_train` as
            a keyword argument. If None, it is `"roc_auc"` for binary
            classification, `"log_loss"` for multiclass and `"rmse"` for
            regression.
        metric_name: Name for a callable metric (required when `metric` is
            callable).
        greater_is_better: Direction of a callable metric. True means higher
            scores are better (default).
        metric_file: Path of a metric file, a custom metric as Python source:
            `NAME`, `GREATER_IS_BETTER`, `DESCRIPTION` (one line on what it
            measures) and `score(y_true, y_pred, y_proba, y_train=None)`. Set
            `SAMPLE_WEIGHT_COLUMN` in the file to pass that column of the main
            table to `score` as the keyword argument `sample_weight`. The
            session keeps a copy and scores every experiment with it. `metric`
            is then None or the file's `NAME`. A custom metric (a file or a
            callable) must score perfect predictions better than a constant one
            on the training target, or the fit is refused. A metric file may
            also define a post-processing step, `fit` and `transform` (see
            `postprocess`).
        postprocess: A built-in post-processing step, fit on out-of-fold
            predictions before the metric scores them: `"cut_points"` (with
            `metric="qwk"`: cut points between the grades), `"temperature"`
            (with `metric="log_loss"`: one temperature for the probabilities)
            or `"threshold"` (on two classes with `metric="accuracy"`,
            `metric="f1_macro"`, or a label-scoring metric file: where to call
            the second class).
            Every experiment and every blend the ensemble tries is scored after
            the step is fit on its own out-of-fold predictions; the final model
            fits it on its out-of-fold predictions and `predict` and
            `predict_proba` apply it. None (default): no step.
        use_ensemble: If True and an ensemble was found, predict with it.
        model: The model the agent runs on, which also picks the agent:
            `"claude-opus-5-6"` (default) or `"claude-fable-5-2"` (also
            `"opus"`, `"fable"`), or an earlier default, `"claude-opus-5-5"`,
            run Claude Code headless, on the user's Claude Code login or
            `ANTHROPIC_API_KEY`; `"gpt-6.3-astra"` or `"gpt-6.2-astra"` (also
            `"codex"`) run Codex headless, on the user's Codex sign-in.
        max_turns: Maximum agent turns, a safety limit (default: 20 per
            experiment).
        working_dir: Directory for the agent's workspace. If None, a temporary
            directory is created.
        n_repeats: Number of repeated CV rounds, each with a different seed;
            the metric is scored per repeat and the scores are averaged.
            `"auto"` scales with sample size: 5 for n<2500, 3 for n<10000, 2
            for n<30000, 1 otherwise (default: 1). Ignored when
            `single_fold=True`.
        n_splits: Number of CV folds per repeat (default: 8). Ignored when
            `single_fold=True`.
        single_fold: If True, score a single fold for faster iteration
            (default: False).
        shuffle: If True, shuffle the training data before fitting and
            predicting, against leakage through the row order (default: False).
        random_state: Seed for `shuffle` (default: 42). The cross-validation
            folds always use seed 42 (43, 44, ... for later repeats).
        effort: Agent effort level: `"low"`, `"medium"`, `"high"`, `"xhigh"`
            or `"max"` (default: `"high"`). Adaptive thinking is always on.
        timeout: Seconds an experiment may take per fold (default: 1800).
        continue_from: Path to a previous session or working directory to
            continue from. It goes on with the session's metric; another
            `metric` or `metric_file` is refused.
        generate_report: If True, write the report after fitting: an HTML
            page and the facts behind it (default: True).
        report_path: Where to write the report's page as well (an `.html`
            path); it always goes to `report.html` in the session directory
            too.
        report_model: The model that writes the report's text. The
            default `"agent"` uses the agent's model for this fit. None
            uses template text without calling a model.
        report_labels: What the report names that the data does not carry:
            `title`, `data` (the table's file name), `target`, `session_id`,
            `model` (the saved model's path) and `context` (the user's own
            words, when the `context` given to `fit` holds more).
        use_portfolio: If True, score a set of proven TabPFN setups right after
            the baseline (default: True).
        table_keys: For each lookup table that joins to the rows by a key, the
            column it joins on, which the main table and the lookup table both
            have. The agent's steps then get only the rows of the entities they
            transform. A lookup table without one is reference data (such as
            the original dataset a synthetic table was made from) and reaches
            them whole.
    """

    def __init__(
        self,
        *,
        max_iterations: int = 20,
        task: str = "classification",
        metric: str | Callable | None = None,
        metric_name: str | None = None,
        greater_is_better: bool = True,
        metric_file: str | None = None,
        postprocess: str | None = None,
        use_ensemble: bool = True,
        model: str = DEFAULT_MODEL,
        max_turns: int | None = None,
        working_dir: str | None = None,
        n_repeats: int | str = 1,
        n_splits: int = 8,
        single_fold: bool = False,
        shuffle: bool = False,
        random_state: int = 42,
        effort: str = DEFAULT_EFFORT,
        timeout: int = 1800,
        continue_from: str | None = None,
        generate_report: bool = True,
        report_path: str | None = None,
        report_model: str | None = "agent",
        report_labels: dict | None = None,
        use_portfolio: bool = True,
        table_keys: dict[str, str] | None = None,
    ) -> None:
        """Store all hyperparameters as attributes (sklearn estimator contract)."""
        self.max_iterations = max_iterations
        self.task = task
        self.metric = metric
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.metric_file = metric_file
        self.postprocess = postprocess
        self.use_ensemble = use_ensemble
        self.model = model
        self.max_turns = max_turns
        self.working_dir = working_dir
        self.n_repeats = n_repeats
        self.n_splits = n_splits
        self.single_fold = single_fold
        self.shuffle = shuffle
        self.random_state = random_state
        self.effort = effort
        self.timeout = timeout
        self.continue_from = continue_from
        self.generate_report = generate_report
        self.report_path = report_path
        self.report_model = report_model
        self.report_labels = report_labels
        self.use_portfolio = use_portfolio
        self.table_keys = table_keys

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: Features,
        y: Target,
        *,
        context: str | None = None,
        unlabeled: pd.DataFrame | None = None,
    ) -> Autofit:
        """Run the agent loop (or load from session) then retrain best pipeline.

        Parameters
        ----------
        X : DataFrame or dict[str, DataFrame]
            Features.  A single DataFrame for single-table workflows, or a
            dict of DataFrames for multi-table workflows.  Raw numpy arrays
            are not accepted — wrap them in `pd.DataFrame` with named
            columns first so the agent can reason about features by name.
        y : Series or DataFrame
            Target.  A Series, or a DataFrame whose first column is the
            target and whose remaining columns are available to a custom
            metric.  Raw numpy arrays are not accepted.
        context : str, optional
            Free-text domain knowledge / problem description that the agent
            should consider.
        unlabeled : DataFrame, optional
            A fixed test set: the rows to predict, with the training columns and
            no target. Then each cross-validation fold's steps also get its
            validation rows from `unlabeled_rows()` in `fit()`, and the final
            model's steps get these rows, so features may use statistics over
            the rows to predict. They never train the model.
        """
        self.unlabeled_ = None if unlabeled is None else pd.DataFrame(unlabeled)
        return self._fit_with_agent(X, y, context=context)

    def predict(self, X: Features) -> np.ndarray:
        """Predict class labels (classification) or target values (regression).

        With a post-processing step, after it: grades for `cut_points`.
        """
        return self._outputs(X)[0]

    def _outputs(
        self, X: Features, *, canonical: bool = False
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Predictions and class probabilities, after the post-processing step.

        The step sees labels as train.csv has them, as when it was fit; they
        come back as the caller's labels (`classes_`), or as train.csv's with
        `canonical`. Regression has no probabilities.
        """
        if self.task == "regression":
            y_pred = self._ensemble_or_single_predict(X, method="predict")
            y_proba = None
        else:
            y_proba = self._ensemble_or_single_predict(X, method="predict_proba")
            classes = getattr(self, "canonical_classes_", self.classes_)
            y_pred = classes[np.argmax(y_proba, axis=1)]
        step = getattr(self, "postprocess_step_", None)
        if step is not None:
            y_pred, y_proba = step.transform(self.postprocess_state_, y_pred, y_proba)
        if self.task != "regression" and not canonical:
            positions = pd.Index(classes).get_indexer(np.asarray(y_pred))
            if (positions < 0).any():
                raise ValueError(
                    "the post-processing step returned labels the training target "
                    "does not have"
                )
            y_pred = self.classes_[positions]
        return np.asarray(y_pred), y_proba

    @staticmethod
    def _pipeline_predict(
        pipeline: Pipeline, X: pd.DataFrame, method: str = "predict"
    ) -> np.ndarray:
        """Predict with one pipeline.

        A regressor predicts with the aggregation its experiment was scored with,
        which `evaluate()` saved on it.
        """
        final_step = pipeline.steps[-1][1]
        if len(pipeline.steps) > 1:
            # Agent-generated transforms can emit ±inf on test rows
            # unseen during CV (e.g. divide-by-zero in a domain ratio).
            # TabPFN accepts NaN but rejects inf, so coerce here.
            Xt = _replace_inf(transform_steps(pipeline[:-1], X))
        else:
            Xt = X
        return getattr(final_step, method)(Xt)

    def _ensemble_or_single_predict(
        self, X: Features, method: str = "predict"
    ) -> np.ndarray:
        """Run prediction using ensemble (if available) or best single pipeline."""
        _require_dataframe(X)
        X, extra_tables = self._resolve_predict_input(X)
        # The fold column only assigns CV folds; fit and retrain drop it too.
        X, _ = _extract_fold_column(X)
        X = _align_to_fit_dtypes(
            canonical_frame(X, str_cols=_object_columns(self._fit_dtypes_)),
            self._fit_dtypes_,
            self._fit_allnull_columns_,
        )

        if (
            self.use_ensemble
            and hasattr(self, "ensemble_pipelines_")
            and self.ensemble_pipelines_
        ):
            for pipeline in self.ensemble_pipelines_:
                self._update_pipeline_tables(pipeline, extra_tables)
            members = self.ensemble_pipelines_
            report = PREDICT_PROGRESS.get()
            preds: list = [None] * len(members)
            workers = predict_workers(X.size, len(members))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                # In the caller's context: its TabPFN (`settings.using`).
                futures = {
                    executor.submit(
                        settings.run_in_context(self._pipeline_predict),
                        pipeline,
                        X,
                        method,
                    ): i
                    for i, pipeline in enumerate(members)
                }
                for done, future in enumerate(as_completed(futures), start=1):
                    preds[futures[future]] = future.result()
                    if report is not None:
                        report(done, len(members))
            combined = sum(
                np.asarray(p, dtype=float) * w
                for p, w in zip(preds, self.ensemble_weights_)
            )
            return combined / sum(self.ensemble_weights_)

        self._update_pipeline_tables(self.best_pipeline_, extra_tables)
        return self._pipeline_predict(self.best_pipeline_, X, method)

    def predict_proba(self, X: Features) -> np.ndarray:
        """Predict class probabilities (classification only).

        With a post-processing step, after it: tempered for `temperature`.
        """
        if self.task == "regression":
            return self._ensemble_or_single_predict(X, method="predict_proba")
        return self._outputs(X)[1]

    # ------------------------------------------------------------------
    # Fit implementations
    # ------------------------------------------------------------------

    def _prepare_data(
        self, X: Features, y: Target
    ) -> tuple[pd.DataFrame, Target, str | list[str]]:
        """Common preprocessing: validate, shuffle, canonicalize."""
        _validate_task(self.task)
        _require_dataframe(X)
        _require_series_or_frame(y)

        # The agent's pipelines only ever see the target through train.csv, so
        # that codec defines the dtype they were authored against and the final
        # retrain has to fit on the same one. Also recovers the underlying dtype
        # of object-dtype labels, which sklearn's type_of_target otherwise calls
        # "unknown" and TabPFN rejects at fit time.
        y_raw = y.reset_index(drop=True)
        y = canonical_target(y_raw)

        if self.task != "regression":
            self.classes_ = _classes_in_fit_order(y_raw, y)
            # The same classes as the pipelines and the post-processing step see
            # them (train.csv's), in the same order.
            self.canonical_classes_ = class_labels(y)

        if isinstance(X, dict):
            tables = {k: v.reset_index(drop=True) for k, v in X.items()}
            X, self.extra_tables_, self.primary_table_name_ = (
                self._split_primary_and_extras(tables, y)
            )
            # Datetime columns are recorded before canonicalization erases
            # their dtype (they become plain strings in the CSV codec).
            self.datetime_columns_ = {
                "train.csv": _datetime_columns(X),
                **{n: _datetime_columns(t) for n, t in self.extra_tables_.items()},
            }
            # Extras go through the same CSV codec as the primary and their
            # canonical dtypes are snapshotted, so predict-time tables match
            # what the agent trained on (it saw the data/*.csv round trip).
            self.extra_tables_ = {
                name: canonical_frame(df) for name, df in self.extra_tables_.items()
            }
            self._extra_fit_dtypes_ = {
                name: dict(df.dtypes) for name, df in self.extra_tables_.items()
            }
            self._extra_fit_allnull_ = {
                name: _allnull_columns(df) for name, df in self.extra_tables_.items()
            }
        else:
            self.extra_tables_ = {}
            self.primary_table_name_ = None
            self._extra_fit_dtypes_ = {}
            self._extra_fit_allnull_ = {}
            self.datetime_columns_ = {"train.csv": _datetime_columns(X)}
            X = X.reset_index(drop=True)

        if isinstance(y, pd.DataFrame):
            y = y.reset_index(drop=True)
            target = list(y.columns)
        else:
            y = y.reset_index(drop=True)
            target = "target"

        target_cols = target if isinstance(target, list) else [target]
        # Both sides are compared as the CSV codec names them: y already went
        # through it and X does below. Canonicalizing only the empty header is
        # enough to reproduce read_csv's handling of integer, missing, and
        # duplicate column names without serializing the feature data twice.
        canonical_x_columns = set(canonical_frame(X.iloc[:0]).columns)
        collisions = sorted(canonical_x_columns & set(target_cols))
        if collisions:
            raise ValueError(
                f"Target column name(s) {collisions} also appear in X. "
                "Rename the conflicting feature(s) before calling fit()."
            )

        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            shuffle_idx = rng.permutation(len(X))
            X = X.iloc[shuffle_idx].reset_index(drop=True)
            y = y.iloc[shuffle_idx].reset_index(drop=True)
            self.shuffle_idx_ = shuffle_idx
        else:
            self.shuffle_idx_ = None

        X = canonical_frame(X)
        # Both sides as the agent reads them, after the CSV codec.
        check_table_keys(X, self.extra_tables_, getattr(self, "table_keys", None))
        X_features, _ = _extract_fold_column(X)
        self._fit_dtypes_ = dict(X_features.dtypes)
        self._fit_allnull_columns_ = _allnull_columns(X_features)

        return X, y, target

    def _fit_with_agent(
        self, X: Features, y: Target, *, context: str | None = None
    ) -> Autofit:
        """Full agent-driven fit."""
        # Refused before the baseline runs, not when the agent starts after it.
        agent_model = model_id(self.model)
        effort_level(self.effort)
        target_name = (
            y.name
            if isinstance(y, pd.Series)
            else (
                y.columns[0] if isinstance(y, pd.DataFrame) and len(y.columns) else None
            )
        )
        X, y, target = self._prepare_data(X, y)
        # The target's name in train.csv, where the post-processing step's
        # out-of-fold rows get their true values (`_fit_postprocess`).
        self.train_target_ = target

        if self.continue_from is not None:
            session_dir = self._resolve_session(self.continue_from)
            self.session_dir_ = session_dir
            n_existing = self._count_experiments(session_dir)
            print(
                f"Continuing session: {session_dir} "
                f"({n_existing} existing experiments)",
                flush=True,
            )

            resolved_wdir = Path(self._resolve_working_dir(self.continue_from))
            self.working_dir_ = str(resolved_wdir)
            if context is not None:
                (resolved_wdir / "context.md").write_text(context)

            # The session's metric and direction stay; only the budget grows.
            budget = read_budget(session_dir)
            self._check_session_metric(session_dir, budget)
            self.metric_ = budget["metric"]
            budget["max_iterations"] = n_existing + self.max_iterations
            (Path(session_dir) / "_budget.json").write_text(json.dumps(budget))

            if self.max_iterations > 0 and not hooks.stop_requested():
                hooks.emit("fit.phase", phase="agent", session_dir=session_dir)
                run_agent_loop(
                    working_dir=str(resolved_wdir),
                    max_iterations=self.max_iterations,
                    model=self.model,
                    max_turns=self.max_turns,
                    effort=self.effort,
                    context=context,
                )
        else:
            if self.working_dir is not None:
                wdir = Path(self.working_dir)
                wdir.mkdir(parents=True, exist_ok=True)
            else:
                wdir = Path(tempfile.mkdtemp(prefix="autofit_"))
            self.working_dir_ = str(wdir)

            self.metric_, custom_metric_info = self._resolve_metric_config(y, X=X)
            if self.metric_ in REGRESSION_OUTPUT_TYPE and self.task != "regression":
                raise ValueError(
                    f"metric {self.metric_!r} scores the target as a regression: "
                    "pass task='regression'"
                )
            if self.metric_ == "qwk":
                grades(y)
            if self.postprocess is not None:
                first = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y
                classes = (
                    None if self.task == "regression" else first.nunique(dropna=True)
                )
                check_postprocess(
                    self.postprocess,
                    self.metric_,
                    self.task,
                    classes,
                    metric_file=custom_metric_info is not None,
                )
            custom_metric_path = None
            if self.metric_file is not None:
                custom_metric_path = str(wdir / "custom_metric.py")
                if (
                    Path(self.metric_file).resolve()
                    != Path(custom_metric_path).resolve()
                ):
                    shutil.copyfile(self.metric_file, custom_metric_path)
            elif custom_metric_info is not None:
                custom_metric_path = str(wdir / "custom_metric.pkl")
                self._serialize_metric(custom_metric_path)

            hooks.emit("fit.phase", phase="setup", working_dir=str(wdir))
            session_dir, baseline_score = setup_working_directory(
                wdir,
                X,
                y,
                target=target,
                task=self.task,
                metric=self.metric_,
                single_fold=self.single_fold,
                n_repeats=self.n_repeats,
                n_splits=self.n_splits,
                timeout=self.timeout,
                context=context,
                custom_metric_path=custom_metric_path,
                custom_metric_info=custom_metric_info,
                postprocess=self.postprocess,
                extra_tables=self.extra_tables_ or None,
                table_keys=self.table_keys,
                datetime_columns=self.datetime_columns_,
                max_iterations=self.max_iterations,
                use_portfolio=self.use_portfolio,
                test_set=self.unlabeled_ is not None,
            )
            self.session_dir_ = session_dir
            print(f"Baseline score: {baseline_score:.4f}", flush=True)

            # Baseline plus any portfolio runs already consumed budget.
            n_recorded = self._count_experiments(session_dir)
            remaining = self.max_iterations - n_recorded
            if remaining > 0 and not hooks.stop_requested():
                hooks.emit("fit.phase", phase="agent", session_dir=session_dir)
                run_agent_loop(
                    working_dir=str(wdir),
                    max_iterations=remaining,
                    model=self.model,
                    max_turns=self.max_turns,
                    effort=self.effort,
                    context=context,
                )

        # Emitted before the rescoring below: the agent loop has ended here.
        hooks.emit("fit.phase", phase="retrain", session_dir=session_dir)
        if any(ensemble_control(session_dir)):
            # The user pinned or excluded members since the last experiment
            # scored the ensemble: score it again before the final model is built.
            metric, custom_metric_path = session_metric(session_dir)
            compute_session_ensemble(
                session_dir,
                data_path=str(Path(session_dir).parent / "train.csv"),
                target=target,
                task=self.task,
                metric=metric,
                custom_metric_path=custom_metric_path,
            )
        self._load_and_retrain(Path(session_dir), X, y)
        self.report_path_ = None
        if self.generate_report:
            labels = {
                "target": None if target_name is None else str(target_name),
                "context": context,
                **(self.report_labels or {}),
            }
            try:
                # The page with template text first: a report exists at once.
                self.report_path_ = str(
                    save_report(
                        Path(session_dir),
                        self.report_path,
                        task=self.task,
                        labels=labels,
                        use_ensemble=self.use_ensemble,
                        y=np.asarray(y) if isinstance(y, pd.Series) else None,
                    )
                )
                # Then the model's text, unless the user stopped the fit: a stop
                # asks for the end, not for another minute of writing.
                report_model = (
                    agent_model if self.report_model == "agent" else self.report_model
                )
                if report_model and not hooks.stop_requested():
                    text = add_text(
                        Path(session_dir), self.report_path, model=report_model
                    )
                    if text is not None:
                        hooks.emit(
                            "report.text",
                            source=text["source"],
                            model=report_model,
                            cost_usd=float(text.get("cost_usd") or 0.0),
                            note=text.get("note"),
                        )
            except Exception as e:
                print(f"[Autofit] Failed to generate report: {e}")
        hooks.emit("fit.phase", phase="done", session_dir=session_dir)
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_and_retrain(self, session_dir: Path, X: pd.DataFrame, y: Target) -> None:
        """Load best pipeline(s) from session and retrain on full data.

        With a post-processing step, fit it on the final model's out-of-fold
        predictions (`fit_final_postprocess`).

        Raises RuntimeError when no usable pipeline exists in the session.
        """
        session_dir = Path(session_dir)
        log_path = session_dir / "experiments.jsonl"
        if not log_path.exists():
            raise RuntimeError(
                f"No experiments.jsonl in session {session_dir} — the session "
                f"produced no results to load."
            )
        _importable(session_dir)

        records = []
        for line in log_path.read_text().strip().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        successful = [r for r in records if r.get("status") == "success"]
        if not successful:
            raise RuntimeError(
                f"No successful experiment records in {log_path} — even the "
                f"baseline failed."
            )
        # The user's exclusions hold for the final model too: an excluded
        # experiment is neither the best pipeline nor an ensemble member.
        excluded = ensemble_control(session_dir)[1]
        if excluded:
            successful = [r for r in successful if Path(r["dir"]).name not in excluded]
            if not successful:
                raise RuntimeError(
                    "Every successful experiment is excluded from the final model; "
                    "exclude fewer."
                )
        if all(r.get("name") == "baseline" for r in successful):
            print(
                "[Autofit] WARNING: no successful experiment beyond the "
                "baseline — scoring the baseline pipeline.",
                flush=True,
            )

        _lower_is_better = not greater_is_better_of(
            read_budget(session_dir), self.metric_
        )

        sorted_records = sorted(
            successful,
            key=lambda r: r["metrics"].get(
                "score", np.inf if _lower_is_better else -np.inf
            ),
            reverse=not _lower_is_better,
        )

        X_for_model, y_for_model = self._prepare_for_model(X, y)

        # No walk-down to a lower-ranked pipeline: scoring anything other than
        # the session's selected best would mislabel the result.
        best_record = sorted_records[0]
        best_exp_key = Path(best_record["dir"]).name
        best_pipeline = self._load_pipeline(best_record["dir"])

        ensemble_info = None
        for r in reversed(records):
            if (r.get("metrics") or {}).get("ensemble_error"):
                break  # the latest ensemble failed: an older one is not it
            weights = (r.get("ensemble") or {}).get("weights")
            if weights and not excluded & set(weights):
                ensemble_info = r["ensemble"]
                break
        if not self.use_ensemble or single_model(session_dir):
            ensemble_info = None

        # A member that fails to load or retrain raises: silently dropping it
        # would score a different ensemble than the session selected.
        members: dict[str, Pipeline] = {}
        for exp_name in (ensemble_info or {}).get("weights") or {}:
            if exp_name == best_exp_key:
                continue
            members[exp_name] = self._load_pipeline(str(session_dir / exp_name))

        def _retrain_one(key: str) -> Pipeline:
            if key == best_exp_key:
                what = f"Best pipeline {best_record.get('name', '?')}"
                pipeline = best_pipeline
            else:
                what, pipeline = f"Ensemble pipeline {key}", members[key]
            try:
                return self._retrain(pipeline, X_for_model, y_for_model)
            except Exception as e:
                raise RuntimeError(f"{what} failed to retrain on full data.") from e

        # The best pipeline and the members retrain together, as many at once as
        # the table's size allows: each waits on the API.
        keys = [best_exp_key, *members]
        with ThreadPoolExecutor(max_workers=fit_workers(X_for_model.size)) as executor:
            retrain = settings.run_in_context(_retrain_one)
            fitted = dict(zip(keys, executor.map(retrain, keys)))
        self.best_pipeline_ = fitted[best_exp_key]
        self.fitted_pipelines_ = fitted
        # The best experiment can sit outside the selected ensemble.
        self.final_experiments_ = (
            list(ensemble_info["weights"]) if ensemble_info else [best_exp_key]
        )
        self.ensemble_pipelines_ = []
        self.ensemble_weights_ = []
        if ensemble_info:
            for exp_name, weight in ensemble_info["weights"].items():
                self.ensemble_pipelines_.append(fitted[exp_name])
                self.ensemble_weights_.append(weight)
        self.postprocess_step_ = session_postprocess(session_dir)
        self.postprocess_state_ = None
        if self.postprocess_step_ is not None:
            self.postprocess_state_ = self._fit_postprocess(
                session_dir,
                dict(ensemble_info["weights"]) if ensemble_info else {best_exp_key: 1},
            )
        # What was built, for the report: it names this model, not one it picks.
        (session_dir / FINAL_MODEL_FILE).write_text(
            json.dumps(
                {
                    "best": best_exp_key,
                    "weights": dict(ensemble_info["weights"])
                    if ensemble_info
                    else None,
                    "score": ensemble_info.get("score") if ensemble_info else None,
                    "postprocess": None
                    if self.postprocess_step_ is None
                    else {
                        "name": self.postprocess_step_.name,
                        "state": self.postprocess_state_,
                    },
                    # A `continue` rebuilds the model once these change.
                    "controls": model_controls(session_dir),
                },
                default=str,
            )
        )

    def _retrain(
        self, pipeline: Pipeline, X_for_model: pd.DataFrame, y_for_model: Target
    ) -> Pipeline:
        """A fresh copy of an experiment's pipeline, fit on all the training rows."""
        fitted = clone(pipeline)
        # The lookup tables passed to this fit, not the ones the session's
        # experiments loaded.
        self._update_pipeline_tables(fitted, getattr(self, "extra_tables_", {}))
        # The test set, for the steps' `unlabeled_rows()`: as the validation rows
        # were in each fold. Without the fold column, like the training rows.
        unlabeled = getattr(self, "unlabeled_", None)
        if unlabeled is not None:
            unlabeled, _ = _extract_fold_column(unlabeled)
        with providing(unlabeled):
            fitted.fit(X_for_model, y_for_model)
        return fitted

    def experiment_model(
        self, experiment: str, X: Features | None = None, y: Target | None = None
    ) -> Autofit:
        """A copy of this model that predicts with one experiment alone.

        Use the folder name of a successful experiment. The best experiment
        and ensemble members reuse their fitted pipelines. Other experiments
        require the original training rows in `X` and `y`. Each experiment
        fits its own post-processing step on its out-of-fold predictions.
        """
        session_dir = Path(self.session_dir_)
        single = copy.copy(self)
        pipeline = getattr(self, "fitted_pipelines_", {}).get(experiment)
        if pipeline is None:
            if X is None or y is None:
                raise ValueError(
                    f"experiment {experiment} is not in the final model: "
                    "fitting it needs the training rows"
                )
            _importable(session_dir)
            loaded = self._load_pipeline(str(session_dir / experiment))
            X_prepared, y_prepared, _ = single._prepare_data(X, y)
            X_fit, y_fit = single._prepare_for_model(X_prepared, y_prepared)
            pipeline = single._retrain(loaded, X_fit, y_fit)
        elif len(pipeline.steps) > 1:
            # Prediction can advance a transformer's RNG or replace its tables.
            # Keep the fitted estimator and training tables shared.
            estimator = pipeline.steps[-1][1]
            pipeline = copy.deepcopy(
                pipeline,
                {id(estimator): estimator, id(self.extra_tables_): self.extra_tables_},
            )
        single.best_pipeline_ = pipeline
        single.fitted_pipelines_ = {experiment: pipeline}
        single.final_experiments_ = [experiment]
        single.ensemble_pipelines_, single.ensemble_weights_ = [], []
        if getattr(self, "postprocess_step_", None) is not None:
            single.postprocess_state_ = single._fit_postprocess(
                session_dir, {experiment: 1}
            )
        return single

    def _fit_postprocess(self, session_dir: Path, weights: dict[str, float]) -> object:
        """The post-processing step's state for the experiments in `weights`."""
        metric, custom_metric_path = session_metric(session_dir)
        return fit_final_postprocess(
            session_dir,
            weights,
            step=self.postprocess_step_,
            data_path=str(Path(session_dir).parent / "train.csv"),
            target=self.train_target_,
            task=self.task,
            metric=metric,
            custom_metric_path=custom_metric_path,
        )

    def _load_pipeline(self, experiment_dir: str) -> Pipeline:
        """Load a serialized pipeline from an experiment directory.

        `pipeline.pkl` is written by `evaluate()` and holds agent-written
        code; loading it runs that code. Only load sessions you created.
        Raises with the reason when it is missing or does not load.
        """
        pkl_path = Path(experiment_dir) / "pipeline.pkl"
        name = Path(experiment_dir).name
        try:
            with open(pkl_path, "rb") as f:
                return cloudpickle.load(f)  # noqa: S301 — a session the user created
        except Exception as e:
            raise RuntimeError(
                f"Experiment {name}'s saved pipeline does not load from "
                f"{pkl_path} ({type(e).__name__}: {e}). Run the experiment again."
            ) from e

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------

    def _resolve_metric_config(
        self, y: Target, *, X: pd.DataFrame | None = None
    ) -> tuple[str, dict | None]:
        """The metric's name and, for a custom one, its name, direction and description.

        A custom metric is checked on the training target first
        (`check_custom_metric`).
        """
        if self.metric_file is not None:
            if not str(self.metric_file).endswith(".py"):
                raise ValueError(f"metric_file {self.metric_file} is not a .py file")
            custom = load_custom_metric(self.metric_file)
            if self.metric is not None and self.metric != custom.name:
                raise ValueError(
                    f"metric {self.metric!r} is not the metric file's NAME "
                    f"{custom.name!r}: give the file alone"
                )
        elif callable(self.metric) and not isinstance(self.metric, str):
            name = self.metric_name or getattr(self.metric, "__name__", "custom_metric")
            custom = CustomMetric(self.metric, name, self.greater_is_better, None)
        else:
            metric = self.metric
            if metric is None:
                if self.task == "regression":
                    metric = "rmse"
                else:
                    y_vals = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y
                    n_classes = pd.Series(y_vals).nunique(dropna=True)
                    metric = "roc_auc" if n_classes == 2 else "log_loss"
            return metric, None
        check_custom_metric(custom, y, self.task, self.postprocess, X=X)
        return custom.name, {
            "name": custom.name,
            "greater_is_better": custom.greater_is_better,
            "description": custom.description,
            "postprocess": custom.postprocess is not None,
        }

    def _check_session_metric(self, session_dir: str, budget: dict) -> None:
        """Refuse to continue a session with another metric than the one it scores.

        Without `metric` and `metric_file`, the session's metric goes on.
        """
        if "metric" not in budget:
            raise RuntimeError(
                f"session {session_dir} has no metric in _budget.json: its setup "
                "did not finish"
            )
        locked = budget["metric"]
        if self.postprocess is not None and self.postprocess != budget.get(
            "postprocess"
        ):
            raise ValueError(
                f"session {session_dir} scores with postprocess "
                f"{budget.get('postprocess')!r}, not {self.postprocess!r}; another "
                "post-processing step needs a new session"
            )
        if self.metric_file is not None:
            if file_sha256(self.metric_file) != budget.get("metric_sha256"):
                raise ValueError(
                    f"{self.metric_file} is not the metric file session "
                    f"{session_dir} scores with ({locked!r}); a changed metric "
                    "needs a new session"
                )
            return
        if self.metric is None:
            return
        given = (
            self.metric
            if isinstance(self.metric, str)
            else self.metric_name or getattr(self.metric, "__name__", "custom_metric")
        )
        if given != locked:
            raise ValueError(
                f"session {session_dir} scores with {locked!r}, not {given!r}; "
                "another metric needs a new session"
            )

    def _serialize_metric(self, path: str) -> None:
        """Serialize callable metric via cloudpickle.

        Written and read only by Autofit, inside the session's own folder.
        """
        bundle = {
            "fn": self.metric,
            "name": self.metric_name
            or getattr(self.metric, "__name__", "custom_metric"),
            "greater_is_better": self.greater_is_better,
        }
        with open(path, "wb") as f:
            pickling.dump(bundle, f)

    # ------------------------------------------------------------------
    # Multi-table helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_primary_and_extras(
        tables: dict,
        y: Target | None,
        primary_name: str | None = None,
    ) -> tuple:
        """Split a dict of tables into primary X and extra lookup tables.

        The primary table is the one whose row count matches y (the
        entity-level table).  All others become extra_tables, which the
        pipeline's transformers take as an init parameter.

        Returns (primary_df, extras_dict, primary_name).
        """
        if primary_name is None:
            y_len = len(y) if y is not None else None

            if y_len is not None:
                for name, df in tables.items():
                    if len(df) == y_len:
                        primary_name = name
                        break

            if primary_name is None:
                primary_name = min(tables, key=lambda n: len(tables[n]))
                print(
                    f"[Autofit] No table row count matches y; selecting "
                    f"'{primary_name}' (smallest, {len(tables[primary_name])} rows) "
                    f"as the primary table.",
                    flush=True,
                )

        primary = tables[primary_name]
        extras = {k: v for k, v in tables.items() if k != primary_name}
        return primary, extras, primary_name

    def _resolve_predict_input(self, X: Features) -> tuple[pd.DataFrame, dict]:
        """Split predict input into (primary_X, extra_tables).

        For dict input: uses the primary table name learned during fit().
        For DataFrame input: no extra tables.
        """
        if isinstance(X, dict):
            primary_name = getattr(self, "primary_table_name_", None)
            primary, extras, _ = self._split_primary_and_extras(
                X,
                y=None,
                primary_name=primary_name,
            )
            # Canonicalize each extra table and align it to the dtypes captured
            # at fit (mirrors the primary's handling), so predict-time tables
            # match what the agent's pipeline was trained on.
            ref = getattr(self, "_extra_fit_dtypes_", {})
            allnull = getattr(self, "_extra_fit_allnull_", {})
            extras = {
                name: _align_to_fit_dtypes(
                    canonical_frame(df, str_cols=_object_columns(ref.get(name) or {})),
                    ref.get(name) or {},
                    allnull.get(name) or (),
                )
                for name, df in extras.items()
            }
            return primary, extras

        return X, {}

    @staticmethod
    def _update_pipeline_tables(pipeline: Pipeline, extra_tables: dict) -> None:
        """Call update_tables() on any pipeline step that supports it.

        Walks nested estimators (sub-pipelines, FeatureUnion, etc.) via
        get_params(deep=True) so transformers below the top level are updated.
        """
        if not extra_tables:
            return
        seen: set[int] = set()
        for obj in pipeline.get_params(deep=True).values():
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            update = getattr(obj, "update_tables", None)
            if callable(update):
                update(extra_tables)

    def _prepare_for_model(self, X: pd.DataFrame, y: Target) -> tuple:
        """Prepare (X, y) for pipeline fitting.

        Drops the fold column and, for multi-column y, keeps only the first
        column as the model target. Returns (X_clean, y_for_model).
        """
        if isinstance(X, pd.DataFrame):
            X, _ = _extract_fold_column(X)

        if isinstance(y, pd.DataFrame) and y.shape[1] > 1:
            return X, y.iloc[:, 0]

        return X, y

    # ------------------------------------------------------------------
    # Session continuation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_session(path: str) -> str:
        """Resolve a path to a session directory.

        Accepts a session dir (has experiments.jsonl) or a working dir (has
        an experiments_* subdir; the most recently written one wins). Returns
        the session dir path.
        """
        p = Path(path)

        if (p / "experiments.jsonl").exists():
            return str(p)

        candidates = []
        for child in p.iterdir():
            if child.is_dir() and child.name.startswith("experiments"):
                jsonl = child / "experiments.jsonl"
                if jsonl.exists():
                    candidates.append((jsonl.stat().st_mtime, str(child)))

        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1]

        raise FileNotFoundError(
            f"No session found in '{path}'. Expected experiments.jsonl or an "
            f"experiments_* subdirectory."
        )

    @staticmethod
    def _resolve_working_dir(path: str) -> str:
        """Resolve a path to the working directory (has program.md)."""
        p = Path(path)
        if (p / "program.md").exists():
            return str(p)
        if (p.parent / "program.md").exists():
            return str(p.parent)
        raise FileNotFoundError(f"Cannot find working directory from '{path}'")

    @staticmethod
    def _count_experiments(session_dir: str) -> int:
        """Count experiments in a session."""
        jsonl = Path(session_dir) / "experiments.jsonl"
        if not jsonl.exists():
            return 0
        return sum(1 for line in jsonl.read_text().strip().splitlines() if line.strip())
