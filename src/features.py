"""Leakage-safe temporal snapshot construction, customer features, and churn labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

HORIZON_DAYS = 90
DEFAULT_ONE_TIME_GAP_DAYS = 90.0

FEATURE_COLUMNS: list[str] = [
    "recency_days",
    "frequency_30d",
    "frequency_90d",
    "frequency_180d",
    "frequency_365d",
    "monetary_90d",
    "monetary_365d",
    "avg_order_value",
    "tenure_days",
    "avg_days_between_orders",
    "recency_vs_usual_gap",
    "order_trend",
    "return_rate",
    "unique_products",
    "is_uk",
]

MONEY_AND_COUNT_FEATURES: list[str] = [
    "frequency_30d",
    "frequency_90d",
    "frequency_180d",
    "frequency_365d",
    "monetary_90d",
    "monetary_365d",
    "avg_order_value",
    "unique_products",
]

OTHER_NUMERIC_FEATURES: list[str] = [
    col for col in FEATURE_COLUMNS if col not in MONEY_AND_COUNT_FEATURES
]

ALL_MONTHLY_SNAPSHOTS: list[pd.Timestamp] = list(
    pd.date_range("2010-06-01", "2011-09-01", freq="MS") + pd.Timedelta(days=9)
)

TRAIN_SNAPSHOTS: list[pd.Timestamp] = list(
    pd.date_range("2010-06-01", "2011-01-01", freq="MS") + pd.Timedelta(days=9)
)

VAL_SNAPSHOTS: list[pd.Timestamp] = [
    pd.Timestamp("2011-04-10"),
    pd.Timestamp("2011-05-10"),
]

TEST_SNAPSHOTS: list[pd.Timestamp] = [
    pd.Timestamp("2011-08-10"),
    pd.Timestamp("2011-09-10"),
]

SCORING_SNAPSHOT = pd.Timestamp("2011-12-10")


@dataclass(frozen=True)
class SplitSchedule:
    """Snapshot dates assigned to each chronological evaluation split."""

    train: tuple[pd.Timestamp, ...]
    val: tuple[pd.Timestamp, ...]
    test: tuple[pd.Timestamp, ...]


def get_split_schedule() -> SplitSchedule:
    """Return the purged chronological train, validation, and test snapshot dates."""
    return SplitSchedule(
        train=tuple(TRAIN_SNAPSHOTS),
        val=tuple(VAL_SNAPSHOTS),
        test=tuple(TEST_SNAPSHOTS),
    )


def assign_split(snapshot_date: pd.Timestamp) -> str:
    """Map a snapshot timestamp to 'train', 'val', 'test', or 'purged'."""
    ts = pd.Timestamp(snapshot_date)
    if ts in TRAIN_SNAPSHOTS:
        return "train"
    if ts in VAL_SNAPSHOTS:
        return "val"
    if ts in TEST_SNAPSHOTS:
        return "test"
    return "purged"


def _count_orders_since(
    orders: pd.DataFrame,
    cutoff: pd.Timestamp,
    col_name: str,
) -> pd.Series:
    """Count distinct invoices per customer with order_date >= cutoff."""
    sub = orders[orders["order_date"] >= cutoff]
    return sub.groupby("customer_id")["invoice"].nunique().rename(col_name)


def _sum_revenue_since(
    tx_hist: pd.DataFrame,
    cutoff: pd.Timestamp,
    col_name: str,
) -> pd.Series:
    """Sum transaction revenue per customer with invoice_date >= cutoff."""
    sub = tx_hist[tx_hist["invoice_date"] >= cutoff]
    return sub.groupby("customer_id")["revenue"].sum().rename(col_name)


def build_snapshot_features(
    transactions: pd.DataFrame,
    returns: pd.DataFrame | None,
    snapshot_date: pd.Timestamp | str,
) -> pd.DataFrame:
    """Build leakage-safe customer features using strictly InvoiceDate < snapshot_date.

    Only customers with at least one purchase strictly before `snapshot_date` are included.
    """
    t = pd.Timestamp(snapshot_date)
    tx_hist = transactions[transactions["invoice_date"] < t]
    if tx_hist.empty:
        cols = ["customer_id", "snapshot_date", *FEATURE_COLUMNS, "avg_90d_spend", "country"]
        return pd.DataFrame(columns=cols)

    orders = (
        tx_hist.sort_values("invoice_date")
        .groupby(["customer_id", "invoice"], as_index=False)
        .agg(
            order_date=("invoice_date", "min"),
            order_revenue=("revenue", "sum"),
            country=("country", "last"),
        )
    )

    cust = (
        orders.sort_values("order_date")
        .groupby("customer_id")
        .agg(
            first_order_date=("order_date", "min"),
            last_order_date=("order_date", "max"),
            total_orders=("invoice", "nunique"),
            total_revenue=("order_revenue", "sum"),
            country=("country", "last"),
        )
    )

    cust["recency_days"] = (t - cust["last_order_date"]).dt.total_seconds() / 86400.0
    cust["tenure_days"] = (t - cust["first_order_date"]).dt.total_seconds() / 86400.0
    cust["avg_order_value"] = cust["total_revenue"] / cust["total_orders"]

    # Frequency windows
    freq_30 = _count_orders_since(orders, t - pd.Timedelta(days=30), "frequency_30d")
    freq_90 = _count_orders_since(orders, t - pd.Timedelta(days=90), "frequency_90d")
    freq_180 = _count_orders_since(orders, t - pd.Timedelta(days=180), "frequency_180d")
    freq_365 = _count_orders_since(orders, t - pd.Timedelta(days=365), "frequency_365d")

    prev_90_orders = orders[
        (orders["order_date"] >= t - pd.Timedelta(days=180))
        & (orders["order_date"] < t - pd.Timedelta(days=90))
    ]
    freq_prev_90 = (
        prev_90_orders.groupby("customer_id")["invoice"]
        .nunique()
        .rename("frequency_prev_90d")
    )

    # Monetary windows
    mon_90 = _sum_revenue_since(tx_hist, t - pd.Timedelta(days=90), "monetary_90d")
    mon_365 = _sum_revenue_since(tx_hist, t - pd.Timedelta(days=365), "monetary_365d")

    # Product breadth
    unique_prod = (
        tx_hist.groupby("customer_id")["stock_code"]
        .nunique()
        .rename("unique_products")
    )

    # Return rate using only returns strictly before T
    if returns is not None and not returns.empty:
        ret_hist = returns[returns["invoice_date"] < t]
        ret_counts = (
            ret_hist.groupby("customer_id")["invoice"]
            .nunique()
            .rename("return_orders")
        )
    else:
        ret_counts = pd.Series(dtype=float, name="return_orders")

    features = cust.join(
        [freq_30, freq_90, freq_180, freq_365, freq_prev_90, mon_90, mon_365, unique_prod, ret_counts],
        how="left",
    )

    zero_fill_cols = [
        "frequency_30d",
        "frequency_90d",
        "frequency_180d",
        "frequency_365d",
        "frequency_prev_90d",
        "monetary_90d",
        "monetary_365d",
        "unique_products",
        "return_orders",
    ]
    features[zero_fill_cols] = features[zero_fill_cols].fillna(0.0)

    # Average days between orders for multi-order customers; NaN for one-time buyers
    span_days = (
        features["last_order_date"] - features["first_order_date"]
    ).dt.total_seconds() / 86400.0
    multi_mask = features["total_orders"] >= 2
    features["avg_days_between_orders"] = np.nan
    features.loc[multi_mask, "avg_days_between_orders"] = (
        span_days.loc[multi_mask] / (features.loc[multi_mask, "total_orders"] - 1.0)
    )

    # Sensible ratio fill for one-time buyers using the 90-day horizon as baseline gap
    denom_gap = features["avg_days_between_orders"].clip(lower=1.0).fillna(
        DEFAULT_ONE_TIME_GAP_DAYS
    )
    features["recency_vs_usual_gap"] = features["recency_days"] / denom_gap

    features["order_trend"] = features["frequency_90d"] - features["frequency_prev_90d"]
    features["return_rate"] = features["return_orders"] / (
        features["total_orders"] + features["return_orders"]
    )
    features["is_uk"] = (features["country"] == "United Kingdom").astype(int)

    effective_tenure = np.clip(features["tenure_days"], 90.0, 365.0)
    features["avg_90d_spend"] = features["monetary_365d"] / effective_tenure * 90.0

    features["snapshot_date"] = t
    features = features.reset_index()

    int_cols = [
        "frequency_30d",
        "frequency_90d",
        "frequency_180d",
        "frequency_365d",
        "unique_products",
        "order_trend",
        "is_uk",
    ]
    for col in int_cols:
        features[col] = features[col].astype(int)

    ordered_cols = [
        "customer_id",
        "snapshot_date",
        *FEATURE_COLUMNS,
        "avg_90d_spend",
        "country",
    ]
    return features[ordered_cols]


def compute_churn_labels(
    transactions: pd.DataFrame,
    customer_ids: pd.Series | Iterable[int],
    snapshot_date: pd.Timestamp | str,
    horizon_days: int = HORIZON_DAYS,
) -> pd.Series:
    """Compute binary churn label: 1 if zero purchases in [T, T + horizon_days), else 0."""
    t = pd.Timestamp(snapshot_date)
    window_end = t + pd.Timedelta(days=horizon_days)
    future_tx = transactions[
        (transactions["invoice_date"] >= t) & (transactions["invoice_date"] < window_end)
    ]
    active_customers = set(future_tx["customer_id"].unique())
    ids = pd.Series(list(customer_ids), dtype=int)
    return (~ids.isin(active_customers)).astype(int)


def build_labeled_snapshots(
    transactions: pd.DataFrame,
    returns: pd.DataFrame | None,
    snapshot_dates: Iterable[pd.Timestamp | str] = ALL_MONTHLY_SNAPSHOTS,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Build stacked feature-label dataset across multiple snapshot dates."""
    frames: list[pd.DataFrame] = []
    for snap in snapshot_dates:
        ts = pd.Timestamp(snap)
        snap_df = build_snapshot_features(transactions, returns, ts)
        if snap_df.empty:
            continue
        snap_df["churn"] = compute_churn_labels(
            transactions=transactions,
            customer_ids=snap_df["customer_id"],
            snapshot_date=ts,
            horizon_days=horizon_days,
        ).to_numpy()
        snap_df["split"] = assign_split(ts)
        frames.append(snap_df)

    if not frames:
        raise ValueError("No snapshot rows generated; check transaction date range.")

    return pd.concat(frames, ignore_index=True)
