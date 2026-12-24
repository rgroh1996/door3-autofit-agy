"""Which table a session ran on, and whether two sessions' scores compare.

A dataset is known by its content, not its path: a moved file, a renamed copy and
the `<name>_folds.csv` copy with a `fold` column all hash the same. The hash covers
every column but `fold`, sorted by name, the target included, so sessions on one
table with different targets share it. One pass over the frame: about a second for
two million rows.

Cross-validated scores of two sessions compare only when they were scored on
exactly the same folds of the same rows and columns, with the same metric: `cv_key`
hashes the table, target, task, metric, the fold settings or assignment, the columns
dropped before the fit, the lookup tables, and `CV_VERSION`. The dataset hash
covers the main table only, so sessions with other lookup tables still list as
runs on the same table.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

# Raise it when Autofit builds its folds differently: keys of older sessions then
# no longer match, and their scores are not compared with newer ones.
CV_VERSION = 2

# The settings that decide which rows validate where, with Autofit's defaults.
_CV_DEFAULTS = {
    "n_splits": 8,
    "n_repeats": 1,
    "single_fold": False,
    "shuffle": False,
    "random_state": 42,
}


def _is_fold(column: object) -> bool:
    return str(column).lower() == "fold"


def table_hash(df: pd.DataFrame, *, keep_fold: bool = False) -> str | None:
    """The content hash of a table; None if unhashable.

    A main table's `fold` column only assigns rows to folds and is left out;
    `keep_fold` keeps it, for a lookup table, where it is data.
    """
    import pandas as pd

    if not keep_fold:
        df = df.drop(columns=[c for c in df.columns if _is_fold(c)])
    df = df[sorted(df.columns, key=str)]
    digest = hashlib.sha256(json.dumps([str(c) for c in df.columns]).encode())
    try:
        rows = pd.util.hash_pandas_object(df, index=False).to_numpy()
    except TypeError:  # cells pandas cannot hash, such as lists
        return None
    digest.update(rows.tobytes())
    return digest.hexdigest()[:16]


def dataset(X: pd.DataFrame, y: pd.Series, *, target: str, source: dict) -> dict:
    """What `session.json` keeps of the training table: hash, name, size, columns."""
    table = X.assign(**{target: y.to_numpy()})
    columns = sorted((str(c) for c in table.columns if not _is_fold(c)))
    return {
        "hash": table_hash(table),
        "name": dataset_name(source),
        "rows": len(table),
        "columns": columns,
    }


def dataset_name(source: dict) -> str:
    """The data file's name without the suffix of a fold copy (`orders_folds_2`)."""
    path = source.get("csv")
    if not path:
        return "data"
    return re.sub(r"_folds(_\d+)?$", "", Path(path).stem) or Path(path).stem


def cv_key(
    config: dict,
    *,
    table: str | None,
    target: str,
    y: pd.Series,
    folds: object = None,
    drop: list[str] | None = None,
    tables: dict[str, str | None] | None = None,
) -> str:
    """A hash of what makes two sessions' cross-validated scores comparable.

    The table's hash (rows and their order decide the k-fold splits), the target,
    task, metric (Autofit's default for the task when none is set; a metric file's
    content too), the post-processing step and the folds:
    the fold assignment of a `fold` column, else the split settings. Columns dropped
    before the fit count too: the table hash covers the whole file. So do the
    lookup tables, by name and content hash (`tables`).
    """
    import numpy as np
    import pandas as pd

    task = config.get("task") or "classification"
    metric = config.get("metric") or default_metric(task, y)
    settings: dict = {
        "version": CV_VERSION,
        "table": table,
        "target": target,
        "task": task,
        "metric": str(metric),
    }
    if config.get("postprocess"):
        settings["postprocess"] = config["postprocess"]
    if config.get("metric_file"):
        settings["metric_file"] = hashlib.sha256(
            Path(config["metric_file"]).read_bytes()
        ).hexdigest()
    if folds is None:
        settings |= {
            k: v if config.get(k) is None else config[k]
            for k, v in _CV_DEFAULTS.items()
        }
    else:
        values = pd.Series(np.asarray(folds))
        settings["single_fold"] = bool(config.get("single_fold"))
        settings["folds"] = hashlib.sha256(
            pd.util.hash_pandas_object(values, index=False).to_numpy().tobytes()
        ).hexdigest()
    if drop:
        settings["drop"] = sorted(drop)
    if tables:
        settings["tables"] = tables
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def default_metric(task: str, y: pd.Series) -> str:
    """The metric Autofit uses when none is given."""
    if task == "regression":
        return "rmse"
    return "roc_auc" if y.nunique() == 2 else "log_loss"


def csv_columns(path: str | Path) -> list[str]:
    """The header of a CSV without `fold`, sorted: a cheap check before a full hash."""
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    return sorted(c for c in header if not _is_fold(c))


def csv_hash(path: str | Path) -> str | None:
    """The content hash of a CSV, read as a session reads it."""
    import pandas as pd

    return table_hash(pd.read_csv(path))
