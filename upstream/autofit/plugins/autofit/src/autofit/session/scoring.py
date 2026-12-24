"""Use a finished session's model: predict new rows, score it on a test set.

Both run in the caller's process; the model calls the TabPFN API, so they need
the TabPFN token (`TABPFN_TOKEN` or the one `autofit login` saved). The test set
is the user's own, given after the fit, so the loop never saw it. `score` reports
the session's metric on it for the final model, for plain TabPFN (the session's
baseline pipeline, fit on the same training rows) and for any experiments the
user picks: numbers, no verdict.

The best experiment and ensemble members reuse their fitted pipelines.
Each call fits any other requested experiment on all training rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import cloudpickle
import numpy as np
import pandas as pd

from autofit.core import Autofit
from autofit.core.data import canonical_target
from autofit.core.evaluate import (
    _call_metric,
    _resolve_metric,
    class_labels,
    session_metric,
)
from autofit.records import experiment_dir_name, greater_is_better, read_budget
from autofit.session.sessions import MAIN_TABLE

Training = tuple[pd.DataFrame, pd.Series, dict[str, pd.DataFrame]]


def load_model(session_dir: str | Path) -> Autofit:
    """The session's fitted `autofit.core.Autofit`.

    model.pkl is written by the session's own host; loading a pickle runs code,
    so load only sessions you started. A model saved with other versions of
    Python or its packages is refused (`sessions.check_model_versions`).
    """
    from autofit.session.sessions import check_model_versions

    path = Path(session_dir) / "model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"session {Path(session_dir).name} has no model yet")
    check_model_versions(session_dir)
    with open(path, "rb") as f:
        return cloudpickle.load(f)


def predict_csv(
    session_dir: str | Path,
    data: str | Path,
    output: str | Path | None = None,
    *,
    tables: dict[str, str] | None = None,
    experiment: str | None = None,
) -> dict:
    """Predict every row of a CSV; write the predictions next to it (or `output`).

    Classification writes the predicted label and one probability column per
    class; regression writes the prediction. The CSV needs every training
    column; columns the model never saw are named in `dropped_columns` and copied
    to the front of the output, so an id still matches each row to its
    prediction. Values the model reads as missing because they are not numbers
    in a column that was numeric at fit are counted per column in
    `coerced_to_missing`. `tables` are new versions of the session's lookup
    tables, by name and CSV path (see `_lookup_tables`). With `experiment` (its
    number, name or folder), that experiment's model predicts instead of the
    final model (`experiment_model`).
    """
    model = load_model(session_dir)
    training = _training(session_dir)
    X_train, _, training_tables = training
    new_tables = _lookup_tables(tables, training_tables)
    df = pd.read_csv(data)
    X, dropped = _features(session_dir, df, X_train)
    used = None
    if experiment is not None:  # after the checks of the data: it may take a fit
        key = experiment_dir_name(model.session_dir_, experiment, succeeded=True)
        model, used = experiment_model(model, key, training)
    features = {MAIN_TABLE: X, **new_tables} if new_tables else X
    out = pd.DataFrame(index=X.index)
    if model.task == "regression":
        out["prediction"] = model.predict(features)
    else:
        # Labels and chances after the post-processing step, as the score has them.
        out["prediction"], proba = model._outputs(features)
        for i, label in enumerate(model.classes_):
            out[f"proba_{label}"] = proba[:, i]
    # A column named like an output one (an earlier predictions file) is left out.
    out = pd.concat([df[[c for c in dropped if c not in out.columns]], out], axis=1)
    key = used["experiment"] if used else None
    path = Path(output) if output else default_output(data, key)
    out.to_csv(path, index=False)
    return {
        "rows": len(out),
        "predictions": str(path.resolve()),
        **({"experiment": used} if used else {}),
        "dropped_columns": dropped,
        "coerced_to_missing": _coerced(X, X_train),
    }


def experiment_model(
    model: Autofit, key: str, training: Training
) -> tuple[Autofit, dict]:
    """Return a successful experiment's model and whether this call fit it."""
    X, y, tables = training
    features = {MAIN_TABLE: X, **tables} if tables else X
    fit_now = key not in getattr(model, "fitted_pipelines_", {})
    return model.experiment_model(key, features, y), {
        "experiment": key,
        "fit_now": fit_now,
    }


def _coerced(X: pd.DataFrame, X_train: pd.DataFrame) -> dict[str, int]:
    """Per column, the values that are not numbers where fit saw a numeric column.

    The model reads them as missing (see `core.autofit._align_to_fit_dtypes`).
    """
    out = {}
    for col in X_train.columns:
        if not pd.api.types.is_numeric_dtype(X_train[col]) or (
            pd.api.types.is_numeric_dtype(X[col])
        ):
            continue
        numeric = pd.to_numeric(X[col], errors="coerce")
        n = int((numeric.isna() & X[col].notna()).sum())
        if n:
            out[str(col)] = n
    return out


def _training(session_dir: str | Path) -> Training:
    """The session's training features, target and lookup tables, as the model saw them.

    A reserved `fold` column assigned the training rows to folds; Autofit drops it
    before fitting, so it is no feature here either.
    """
    from autofit.core.evaluate import _extract_fold_column

    with open(Path(session_dir) / "train.pkl", "rb") as f:
        X, y = cloudpickle.load(f)  # written by the session's host
    tables = {}
    if isinstance(X, dict):
        tables = {name: t for name, t in X.items() if name != MAIN_TABLE}
        X = X[MAIN_TABLE]
    return _extract_fold_column(X)[0], y, tables


def _lookup_tables(
    tables: dict[str, str] | None, training: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """New versions of the lookup tables, read from their CSVs.

    None keeps the tables the model was fit with. Otherwise every training table
    is needed, with all its columns: Autofit swaps in the whole set at once. Other
    columns are left out: a pipeline that finds its join key among the columns its
    tables share could otherwise join on one of them.
    """
    if not tables:
        return {}
    if set(tables) != set(training):
        trained = ", ".join(sorted(training)) or "none"
        raise ValueError(
            f"the session's lookup tables are {trained}: give all of them, or none "
            f"to keep the ones it was fit with (got {', '.join(sorted(tables))})"
        )
    out = {}
    for name, path in tables.items():
        df = pd.read_csv(path)
        missing = [c for c in training[name].columns if c not in df.columns]
        if missing:
            raise ValueError(f"table {name!r} lacks training columns: {missing}")
        out[name] = df[list(training[name].columns)]
    return out


def _features(
    session_dir: str | Path, df: pd.DataFrame, X_train: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """The training columns of `df`, in their order, and the other columns.

    A missing training column is an error: the model needs it. The target
    column, when there, is no feature and goes without a mention.
    """
    from autofit.core.evaluate import _extract_fold_column

    if X_train is None:
        X_train, _, _ = _training(session_dir)
    df, _ = _extract_fold_column(df)  # new rows need not have one
    columns = [str(c) for c in X_train.columns]
    df = df.rename(columns=str)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"the data lacks training columns: {missing}")
    target = (_meta(session_dir).get("data") or {}).get("target")
    dropped = [c for c in df.columns if c not in columns and c != target]
    return df[columns].set_axis(list(X_train.columns), axis=1), dropped


def score_csv(
    session_dir: str | Path,
    test: str | Path,
    *,
    tables: dict[str, str] | None = None,
    experiments: list[str] | None = None,
) -> dict:
    """The session's metric on a labeled test set: final model and plain TabPFN.

    `tables` are new versions of the lookup tables, as for `predict_csv`. Plain
    TabPFN reads the test set alone. Score each of `experiments` on the same
    labeled rows. Count rows without a target in `unlabeled_rows`.
    """
    model = load_model(session_dir)
    meta = _meta(session_dir)
    target = (meta.get("data") or {}).get("target")
    # The target as text: a blank would make integer labels floats (1.0, not 1).
    # They are read as numbers again once the blanks are left out.
    df = pd.read_csv(test, dtype={target: str} if target else None)
    if not target or target not in df.columns:
        raise ValueError(f"the test set needs the target column {target!r}")
    # No metric can score a row without a target.
    labeled = df[target].notna()
    if not labeled.any():
        raise ValueError(f"the test set has no values in its target column {target!r}")
    df = df[labeled].reset_index(drop=True)
    y = canonical_target(df[target])
    _check_labels(model, y)  # before the baseline's refit, which takes a while
    training = _training(session_dir)
    X_train, y_train, training_tables = training
    new_tables = _lookup_tables(tables, training_tables)
    X, dropped = _features(session_dir, df.drop(columns=[target]), X_train)
    features = {MAIN_TABLE: X, **new_tables} if new_tables else X
    # Resolve all requests before spending a fit on any of them.
    session = Path(model.session_dir_)
    keys = dict.fromkeys(
        experiment_dir_name(session, ref, succeeded=True) for ref in experiments or []
    )
    baseline_key = experiment_dir_name(session, "baseline", succeeded=True)
    metric, custom_metric_path = session_metric(session)
    fn, _ = _resolve_metric(metric, custom_metric_path, X=X)
    baseline, baseline_info = experiment_model(model, baseline_key, training)
    tabpfn = _score(baseline, fn, X, y, y_train)
    picked = []
    for key in keys:
        if key == baseline_key:
            picked.append({**baseline_info, "score": tabpfn})
        else:
            single, info = experiment_model(model, key, training)
            picked.append({**info, "score": _score(single, fn, features, y, y_train)})
    return {
        "metric": metric,
        "greater_is_better": greater_is_better(read_budget(session), metric),
        "rows": len(y),
        "unlabeled_rows": int((~labeled).sum()),
        "final_model": getattr(model, "final_experiments_", None),
        "autofit": _score(model, fn, features, y, y_train),
        "tabpfn": tabpfn,
        **({"experiments": picked} if experiments else {}),
        "dropped_columns": dropped,
        "coerced_to_missing": _coerced(X, X_train),
    }


def _check_labels(model: object, y: pd.Series) -> None:
    """A classifier can be scored only on labels it was trained on."""
    if model.task == "regression":
        return
    known = set(model.classes_)
    unknown = sorted({str(v) for v in y if v not in known})
    if unknown:
        raise ValueError(f"the test set has labels the model never saw: {unknown}")


def _score(
    model: object,
    fn: Callable,
    X: pd.DataFrame | dict[str, pd.DataFrame],
    y: pd.Series,
    y_train: pd.Series,
) -> float:
    """The metric on test rows, called as `evaluate()` calls it.

    Labels as `train.csv` has them, the predicted label the most likely class,
    the probability columns in the sorted training classes' order, and the whole
    training target as `y_train` (so log loss covers a class the test set lacks).
    Both come after the model's post-processing step, fit on the training rows'
    out-of-fold predictions: the test rows tune nothing.
    """
    y_true, y_train = canonical_target(y), canonical_target(y_train)
    if model.task == "regression":
        return float(_call_metric(fn, y_true, model.predict(X), None, y_train=y_train))
    if getattr(model, "postprocess_step_", None) is not None:
        pred, proba = model._outputs(X, canonical=True)
    else:
        proba = model.predict_proba(X)
        pred = class_labels(y_train)[np.argmax(proba, axis=1)]
    return float(_call_metric(fn, y_true, pred, proba, y_train=y_train))


def _meta(session_dir: str | Path) -> dict:
    try:
        return json.loads((Path(session_dir) / "session.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def default_output(data: str | Path, experiment: str | None = None) -> Path:
    """Where `predict_csv` writes without an `output`: next to the data.

    An experiment's predictions name it, so they do not replace the final model's.
    """
    suffix = f".{experiment}" if experiment else ""
    return Path(data).with_suffix(f"{suffix}.predictions.csv")
