"""Tests for autofit.core.data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from autofit.core.data import canonical_frame, canonical_target, load_data


def test__canonical_frame__extension_dtypes__collapse_to_csv_dtypes() -> None:
    X = pd.DataFrame(
        {
            "s": pd.Series(["a", "b", None], dtype="string"),
            "i": pd.Series([1, 2, pd.NA], dtype="Int64"),
            "b": pd.Series([True, False, True], dtype="boolean"),
            "cat": pd.Categorical(["x", "y", "x"]),
            "cat_int": pd.Categorical([1, 2, 1]),
        }
    )
    out = canonical_frame(X)
    assert out["s"].dtype == object
    assert pd.isna(out["s"].iloc[2])
    assert out["i"].dtype == "float64"
    assert out["b"].dtype == bool
    assert out["cat"].dtype == object
    assert out["cat_int"].dtype == "int64"


def test__canonical_frame__datetime_and_timedelta__become_strings() -> None:
    X = pd.DataFrame(
        {
            "dt": pd.to_datetime(
                ["2021-01-01", None, "2021-06-01 12:30:00"], format="mixed"
            ),
            "td": pd.to_timedelta(["1 days", "2 days", None]),
        }
    )
    out = canonical_frame(X)
    assert out["dt"].dtype == object
    # A column with any intraday time renders every value with a time part.
    assert out["dt"].iloc[0] == "2021-01-01 00:00:00"
    assert pd.isna(out["dt"].iloc[1])
    assert out["td"].dtype == object
    assert pd.isna(out["td"].iloc[2])


def test__canonical_frame__na_like_strings__become_nan() -> None:
    X = pd.DataFrame({"a": ["NA", "5", "7"], "b": ["", "x", "y"]})
    out = canonical_frame(X)
    assert out["a"].dtype == "float64"
    assert pd.isna(out["a"].iloc[0])
    assert out["a"].iloc[1] == 5.0
    assert pd.isna(out["b"].iloc[0])


def test__canonical_frame__str_cols__pins_numeric_looking_values_to_strings() -> None:
    X = pd.DataFrame({"code": [12, 34], "n": [1, 2]})
    out = canonical_frame(X, str_cols=["code", "not_present"])
    assert out["code"].tolist() == ["12", "34"]
    assert out["n"].dtype == "int64"


def test__canonical_frame__str_cols__na_filtering_still_applies() -> None:
    X = pd.DataFrame({"code": ["NA", "x", None]})
    out = canonical_frame(X, str_cols=["code"])
    assert pd.isna(out["code"].iloc[0])
    assert out["code"].iloc[1] == "x"
    assert pd.isna(out["code"].iloc[2])


def test__canonical_frame__applied_twice__is_idempotent() -> None:
    X = pd.DataFrame(
        {
            "num_str": ["01", "2", "3"],
            "f": [1.5, float("nan"), 3.25],
            "s": ["a", "b", None],
            "dt": pd.to_datetime(["2021-01-01", "2021-02-01", None]),
        }
    )
    once = canonical_frame(X)
    twice = canonical_frame(once)
    pd.testing.assert_frame_equal(once, twice)


def test__canonical_target__string_category_labels__become_numeric() -> None:
    y = pd.Series(pd.Categorical(["-1", "1", "-1"]), name="appetency")
    out = canonical_target(y)
    assert out.dtype == "int64"
    assert out.tolist() == [-1, 1, -1]
    assert out.name == "appetency"


def test__canonical_target__matches_load_data_inference(tmp_path: Path) -> None:
    """The target the retrain fits on must match the one the agent's CV saw."""
    y = pd.Series(pd.Categorical(["-1", "1", "-1"]), name="target")

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    df["target"] = y.values
    path = tmp_path / "train.csv"
    df.to_csv(path, index=False)
    _, y_loaded = load_data(str(path), target="target")

    pd.testing.assert_series_equal(canonical_target(y), y_loaded)


def test__canonical_target__multi_column__round_trips_each_column() -> None:
    y = pd.DataFrame({"t1": [1.5, 2.5], "t2": pd.Categorical(["1", "0"])})
    out = canonical_target(y)
    assert out["t1"].dtype == "float64"
    assert out["t2"].dtype == "int64"


def test__canonical_frame__matches_load_data_inference(tmp_path: Path) -> None:
    """The in-memory round trip must infer the same dtypes as the agent's read."""
    X = pd.DataFrame(
        {
            "s": pd.Series(["a", None, "c"], dtype="string"),
            "i": pd.Series([1, 2, pd.NA], dtype="Int64"),
            "na": ["NA", "5", "7"],
            "dt": pd.to_datetime(["2021-01-01", "2021-02-01", None]),
        }
    )
    canonical = canonical_frame(X)

    df = canonical.copy()
    df["target"] = [0, 1, 0]
    path = tmp_path / "train.csv"
    df.to_csv(path, index=False)
    X_loaded, _ = load_data(str(path), target="target")

    pd.testing.assert_frame_equal(canonical, X_loaded)
