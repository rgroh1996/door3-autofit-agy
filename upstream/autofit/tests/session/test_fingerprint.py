from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from autofit.session import fingerprint
from autofit.session.host import load_data


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "amount": rng.normal(size=50),
            "items": rng.integers(1, 5, 50),
            "store": rng.choice(["a", "b"], 50),
            "returned": rng.integers(0, 2, 50),
        }
    )


def test__table_hash__fold_copy_with_columns_reordered__same_hash() -> None:
    df = _table()
    copy = df[df.columns[::-1]].assign(Fold=np.arange(50) % 5)

    assert fingerprint.table_hash(copy) == fingerprint.table_hash(df)


def test__table_hash__keep_fold__a_lookup_tables_fold_column_counts() -> None:
    df = _table().assign(fold=np.arange(50) % 5)
    other = df.assign(fold=np.arange(50) % 3)

    assert fingerprint.table_hash(df, keep_fold=True) != fingerprint.table_hash(
        other, keep_fold=True
    )


def test__table_hash__one_value_changed__different_hash() -> None:
    df = _table()
    changed = df.copy()
    changed.loc[3, "items"] += 1

    assert fingerprint.table_hash(changed) != fingerprint.table_hash(df)


def test__dataset__csv_split_by_its_target__same_hash_as_the_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "orders_folds_2.csv"
    _table().assign(fold=np.arange(50) % 5).to_csv(path, index=False)
    source = {"csv": str(path), "target": "items"}
    X, y = load_data(source)

    found = fingerprint.dataset(X, y, target="items", source=source)

    assert found["hash"] == fingerprint.csv_hash(path)
    assert found["name"] == "orders"
    assert found["columns"] == fingerprint.csv_columns(path)
    assert found["rows"] == 50


def test__cv_key__default_metric_and_split_settings_spelled_out__same_key() -> None:
    y = _table()["returned"]
    implicit = fingerprint.cv_key(
        {"task": "classification"}, table="t1", target="returned", y=y
    )
    spelled = fingerprint.cv_key(
        {"task": "classification", "metric": "roc_auc", "n_splits": 8, "n_repeats": 1},
        table="t1",
        target="returned",
        y=y,
    )

    assert implicit == spelled


def test__cv_key__other_rows_metric_folds_or_target__different_key() -> None:
    y = _table()["returned"]
    config = {"task": "classification"}
    folds = np.arange(50) % 5

    def key(config: dict = config, **change: object) -> str:
        args = {"table": "t1", "target": "returned", "y": y, "folds": folds} | change
        return fingerprint.cv_key(config, **args)

    base = key()

    assert base == key()
    assert base != key(table="t2")
    assert base != key(config={**config, "metric": "log_loss"})
    assert base != key(folds=np.arange(50) % 4)
    assert base != key(target="kept")
    assert base != key(config={**config, "single_fold": True})


def test__cv_key__dropped_columns__different_key_and_empty_drop_same_as_none() -> None:
    y = _table()["returned"]

    def key(**change: object) -> str:
        args = {"table": "t1", "target": "returned", "y": y} | change
        return fingerprint.cv_key({"task": "classification"}, **args)

    assert key(drop=["b", "a"]) != key()
    assert key(drop=["b", "a"]) == key(drop=["a", "b"])
    assert key(drop=[]) == key()


def test__cv_key__metric_file__same_content_same_key_other_content_not(
    tmp_path: Path,
) -> None:
    y = _table()["returned"]
    first, copy, other = (tmp_path / n for n in ("a.py", "b.py", "c.py"))
    first.write_text("NAME = 'cost'\n")
    copy.write_text("NAME = 'cost'\n")
    other.write_text("NAME = 'cost'  # 5 per miss\n")

    def key(path: Path) -> str:
        config = {"task": "classification", "metric": "cost", "metric_file": str(path)}
        return fingerprint.cv_key(config, table="t1", target="returned", y=y)

    assert key(first) == key(copy)
    assert key(first) != key(other)


def test__cv_key__lookup_tables__by_name_and_content() -> None:
    y = _table()["returned"]

    def key(**change: object) -> str:
        args = {"table": "t1", "target": "returned", "y": y} | change
        return fingerprint.cv_key({"task": "classification"}, **args)

    assert key(tables={"orders": "h1"}) != key()
    assert key(tables={"orders": "h1"}) != key(tables={"orders": "h2"})
    assert key(tables={"orders": "h1"}) != key(tables={"events": "h1"})
    assert key(tables={}) == key()


def test__cv_key__postprocess__another_step_another_key() -> None:
    y = _table()["returned"]

    def key(**config: object) -> str:
        config = {"task": "regression", "metric": "qwk"} | config
        return fingerprint.cv_key(config, table="t1", target="returned", y=y)

    assert key(postprocess="cut_points") != key()
    assert key(postprocess=None) == key()
