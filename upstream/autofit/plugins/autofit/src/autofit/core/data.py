"""Helpers for loading datasets and splitting them into features and targets."""

from __future__ import annotations

import io
from collections.abc import Collection
from pathlib import Path

import pandas as pd

# Single source of truth for CSV parsing: `load_data` (the agent's CV runs)
# and `canonical_frame` (fit/retrain/predict) must infer identical dtypes.
_READ_CSV_KWARGS = {"low_memory": False, "float_precision": "round_trip"}


def canonical_frame(df: pd.DataFrame, str_cols: Collection[str] = ()) -> pd.DataFrame:
    """Round-trip a frame through the CSV codec that produces `train.csv`.

    The agent authors and validates pipelines against `train.csv` re-read
    with `pd.read_csv`, so that codec defines the canonical dtype space.
    Routing every frame (fit, final retrain, predict) through the same
    round trip guarantees pipelines see the dtypes they were validated on:
    datetimes become ISO strings, pandas extension dtypes collapse to numpy
    dtypes, NA-like strings ("NA", "") become NaN, and column labels become
    strings — exactly as `pd.read_csv` would produce them.

    `str_cols` pins the named columns to string parsing instead of
    inference (NA filtering still applies). Used at predict time for
    columns that were object at fit: a predict batch holding only e.g.
    digit-like codes would otherwise parse numeric, and its python-int
    values would no longer match the string categories the pipeline
    learned. Column names absent from `df` are ignored.
    """
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    dtype = dict.fromkeys(str_cols, str) or None
    return pd.read_csv(buf, dtype=dtype, **_READ_CSV_KWARGS)


def canonical_target(y: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Round-trip a target through the same CSV codec as `canonical_frame`.

    The target reaches the agent's pipelines only via `train.csv`, so the
    codec's inference is what defines the dtype they were authored and
    validated against: string-encoded numeric labels become int64, object
    columns holding python numbers collapse to numpy dtypes. Applying it
    here makes the final retrain fit on that same representation instead of
    the caller's raw labels, which a pipeline that uses `y` numerically
    (correlation filters, target encoding) would otherwise choke on.
    """
    if isinstance(y, pd.DataFrame):
        return canonical_frame(y)
    return canonical_frame(y.to_frame(name="target"))["target"].rename(y.name)


def load_table(path: str) -> pd.DataFrame:
    """Load a lookup-table CSV with the same parsing as `load_data`.

    Used by generated multi-table `train.py` scripts so the tables the
    agent's pipelines store at CV time are parsed identically to the
    canonicalized tables swapped in at predict time.
    """
    return pd.read_csv(path, **_READ_CSV_KWARGS)


def load_data(
    path: str,
    *,
    target: str | list[str],
) -> tuple[pd.DataFrame, pd.Series | pd.DataFrame]:
    """Load a data file and split into features and target(s).

    When *target* is a single string, returns `(X, y)` where *y* is a
    Series.  When *target* is a list of column names, *y* is a DataFrame
    with those columns.
    """
    p = Path(path)
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, **_READ_CSV_KWARGS)

    if isinstance(target, str):
        target_cols = [target]
    else:
        target_cols = list(target)

    for col in target_cols:
        if col not in df.columns:
            raise ValueError(
                f"Target column '{col}' not found. Available: {list(df.columns)}"
            )

    if len(target_cols) == 1 and isinstance(target, str):
        y = df[target_cols[0]]
    else:
        y = df[target_cols]

    X = df.drop(columns=target_cols)
    return X, y
