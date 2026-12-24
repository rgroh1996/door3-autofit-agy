"""Multi-table Brazilian E-Commerce Fulfillment SLA dataset builder (Olist)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

OLIST_BASE_URL = (
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"
)
RAW_FILES = (
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
)


def download_raw_olist(raw_dir: Path) -> dict[str, Path]:
    """Download official Olist relational CSVs if not already cached locally."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in RAW_FILES:
        dest = raw_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            req = urllib.request.Request(
                OLIST_BASE_URL + fname,
                headers={"User-Agent": "autofit-agy-benchmark/0.1"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
        paths[fname] = dest
    return paths


def prepare_olist_sla_dataset(
    raw_dir: Path,
    out_dir: Path,
    *,
    n_train: int = 3500,
    n_test: int = 1500,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """Build the 6-table causal Olist Carrier SLA Breach benchmark.

    Prediction point: `order_approved_at` (strictly before carrier handoff or
    delivery). All post-approval timestamps (`order_delivered_carrier_date`,
    `order_delivered_customer_date`, `order_status`) are dropped from features.

    Temporal split with embargo:
    - Train pool: orders approved between 2018-01-01 and 2018-02-15.
    - Embargo gap: 14 days (2018-02-16 .. 2018-03-01) so short/medium transit
      outcomes settle before the holdout period begins.
    - Out-of-time holdout test pool: orders approved between 2018-03-02 and
      2018-03-31 (a genuine logistics stress regime in Brazil).
    """
    download_raw_olist(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    customers = pd.read_csv(raw_dir / "olist_customers_dataset.csv")
    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    payments = pd.read_csv(raw_dir / "olist_order_payments_dataset.csv")
    products = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    sellers = pd.read_csv(raw_dir / "olist_sellers_dataset.csv")
    geo = pd.read_csv(raw_dir / "olist_geolocation_dataset.csv")
    cat_tr = pd.read_csv(raw_dir / "product_category_name_translation.csv")

    # Keep orders that reached approval, have at least one item, and have a known
    # delivery outcome (delivered, or shipped past estimated delivery date).
    orders = orders[
        orders["order_approved_at"].notna()
        & orders["order_estimated_delivery_date"].notna()
        & orders["order_status"].isin(["delivered", "shipped"])
    ].copy()
    orders = orders[orders["order_id"].isin(set(items["order_id"]))].copy()

    approved_dt = pd.to_datetime(orders["order_approved_at"])
    est_dt = pd.to_datetime(orders["order_estimated_delivery_date"])
    deliv_dt = pd.to_datetime(orders["order_delivered_customer_date"])

    # SLA breach: delivered strictly after promised estimated delivery date
    # (note Olist stores estimated_delivery_date at midnight 00:00:00 of the
    # promised day, so give until 23:59:59 of that promised calendar day), or
    # still stuck in `shipped` without ever reaching the customer.
    est_end_of_day = est_dt + pd.Timedelta(hours=23, minutes=59, seconds=59)
    orders["sla_breach"] = (
        (deliv_dt.isna() & (orders["order_status"] == "shipped"))
        | (deliv_dt > est_end_of_day)
    ).astype(int)
    orders["_approved_dt"] = approved_dt

    orders = orders.merge(
        customers[
            [
                "customer_id",
                "customer_unique_id",
                "customer_zip_code_prefix",
                "customer_city",
                "customer_state",
            ]
        ],
        on="customer_id",
        how="left",
    )
    orders["customer_zip_code_prefix"] = (
        orders["customer_zip_code_prefix"].fillna(0).astype(int).astype(str).str.zfill(5)
    )

    train_pool = orders[
        (orders["_approved_dt"] >= pd.Timestamp("2018-01-01"))
        & (orders["_approved_dt"] < pd.Timestamp("2018-02-16"))
    ].sort_values("_approved_dt")

    test_pool = orders[
        (orders["_approved_dt"] >= pd.Timestamp("2018-03-02"))
        & (orders["_approved_dt"] < pd.Timestamp("2018-04-01"))
    ].sort_values("_approved_dt")

    rng = np.random.RandomState(seed)
    if len(train_pool) > n_train:
        chosen_tr = np.sort(rng.choice(len(train_pool), size=n_train, replace=False))
        train_df = train_pool.iloc[chosen_tr].reset_index(drop=True)
    else:
        train_df = train_pool.reset_index(drop=True)

    if len(test_pool) > n_test:
        chosen_te = np.sort(rng.choice(len(test_pool), size=n_test, replace=False))
        test_df = test_pool.iloc[chosen_te].reset_index(drop=True)
    else:
        test_df = test_pool.reset_index(drop=True)

    # Locked 5-fold StratifiedKFold stored directly in `fold` column so every
    # coding agent (Antigravity, Codex, Claude) evaluates on identical splits.
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(train_df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        skf.split(train_df, train_df["sla_breach"])
    ):
        folds[val_idx] = fold_idx
    train_df["fold"] = folds

    feature_cols = [
        "order_id",
        "customer_id",
        "customer_unique_id",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
    ]

    train_out = train_df[[*feature_cols, "fold", "sla_breach"]].copy()
    test_features_out = test_df[feature_cols].copy()
    test_labels_out = test_df[["order_id", "sla_breach"]].copy()

    active_orders = set(train_out["order_id"]) | set(test_features_out["order_id"])
    items_sub = items[items["order_id"].isin(active_orders)].copy()
    payments_sub = payments[payments["order_id"].isin(active_orders)].copy()

    active_products = set(items_sub["product_id"])
    products_sub = products[products["product_id"].isin(active_products)].merge(
        cat_tr, on="product_category_name", how="left"
    )
    products_sub["product_category"] = products_sub[
        "product_category_name_english"
    ].fillna(products_sub["product_category_name"].fillna("unknown"))
    products_sub = products_sub[
        [
            "product_id",
            "product_category",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ].copy()

    active_sellers = set(items_sub["seller_id"])
    sellers_sub = sellers[sellers["seller_id"].isin(active_sellers)].copy()
    sellers_sub["seller_zip_code_prefix"] = (
        sellers_sub["seller_zip_code_prefix"]
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(5)
    )

    geo["zip_code_prefix"] = (
        geo["geolocation_zip_code_prefix"]
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(5)
    )
    zip_geo = (
        geo.groupby("zip_code_prefix", as_index=False)
        .agg(
            lat=("geolocation_lat", "median"),
            lng=("geolocation_lng", "median"),
        )
        .sort_values("zip_code_prefix")
        .reset_index(drop=True)
    )

    train_out.to_csv(out_dir / "train.csv", index=False)
    test_features_out.to_csv(out_dir / "test_features.csv", index=False)
    test_labels_out.to_csv(out_dir / "test_labels.csv", index=False)
    items_sub.to_csv(out_dir / "items.csv", index=False)
    payments_sub.to_csv(out_dir / "payments.csv", index=False)
    products_sub.to_csv(out_dir / "products.csv", index=False)
    sellers_sub.to_csv(out_dir / "sellers.csv", index=False)
    zip_geo.to_csv(out_dir / "zip_geo.csv", index=False)

    summary = {
        "n_train": len(train_out),
        "n_test": len(test_features_out),
        "n_splits": n_splits,
        "train_positive_rate": round(float(train_out["sla_breach"].mean()), 4),
        "test_positive_rate": round(float(test_labels_out["sla_breach"].mean()), 4),
        "train_window": [
            str(train_df["_approved_dt"].min()),
            str(train_df["_approved_dt"].max()),
        ],
        "test_window": [
            str(test_df["_approved_dt"].min()),
            str(test_df["_approved_dt"].max()),
        ],
        "tables": {
            "train": list(train_out.shape),
            "test_features": list(test_features_out.shape),
            "items": list(items_sub.shape),
            "payments": list(payments_sub.shape),
            "products": list(products_sub.shape),
            "sellers": list(sellers_sub.shape),
            "zip_geo": list(zip_geo.shape),
        },
        "join_keys": {"items": "order_id", "payments": "order_id"},
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
