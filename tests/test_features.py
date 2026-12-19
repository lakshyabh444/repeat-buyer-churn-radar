"""Unit tests for leakage-safe feature construction and churn labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_snapshot_features, compute_churn_labels


def _make_sample_transactions() -> pd.DataFrame:
    """Create a tiny hand-crafted transaction dataset around T = 2011-01-10."""
    rows = [
        # Customer 1: two purchases before T (30d and 10d before), one purchase inside [T, T+90d)
        {
            "invoice": "1001",
            "stock_code": "A1",
            "quantity": 2,
            "price": 10.0,
            "revenue": 20.0,
            "invoice_date": pd.Timestamp("2010-12-11 10:00:00"),
            "customer_id": 1,
            "country": "United Kingdom",
        },
        {
            "invoice": "1002",
            "stock_code": "A2",
            "quantity": 3,
            "price": 10.0,
            "revenue": 30.0,
            "invoice_date": pd.Timestamp("2010-12-31 12:00:00"),
            "customer_id": 1,
            "country": "United Kingdom",
        },
        {
            "invoice": "1003",
            "stock_code": "A3",
            "quantity": 5,
            "price": 100.0,
            "revenue": 500.0,
            "invoice_date": pd.Timestamp("2011-01-10 00:00:00"),  # Exactly at T!
            "customer_id": 1,
            "country": "United Kingdom",
        },
        # Customer 2: one purchase before T, one purchase strictly at T + 90d (outside [T, T+90d))
        {
            "invoice": "2001",
            "stock_code": "B1",
            "quantity": 1,
            "price": 50.0,
            "revenue": 50.0,
            "invoice_date": pd.Timestamp("2010-11-11 00:00:00"),  # 60 days before T
            "customer_id": 2,
            "country": "France",
        },
        {
            "invoice": "2002",
            "stock_code": "B2",
            "quantity": 1,
            "price": 999.0,
            "revenue": 999.0,
            "invoice_date": pd.Timestamp("2011-04-10 00:00:00"),  # Exactly T + 90 days
            "customer_id": 2,
            "country": "France",
        },
        # Customer 3: zero purchases before T, only a purchase after T -> must NOT appear at T
        {
            "invoice": "3001",
            "stock_code": "C1",
            "quantity": 1,
            "price": 25.0,
            "revenue": 25.0,
            "invoice_date": pd.Timestamp("2011-01-15 09:00:00"),
            "customer_id": 3,
            "country": "United Kingdom",
        },
    ]
    return pd.DataFrame(rows)


def _make_sample_returns() -> pd.DataFrame:
    """Create sample returns before and after T = 2011-01-10."""
    return pd.DataFrame(
        [
            {
                "invoice": "C1001",
                "stock_code": "A1",
                "quantity": -1,
                "price": 10.0,
                "revenue": -10.0,
                "invoice_date": pd.Timestamp("2010-12-20 09:00:00"),
                "customer_id": 1,
                "country": "United Kingdom",
            },
            {
                "invoice": "C2001",
                "stock_code": "B1",
                "quantity": -1,
                "price": 50.0,
                "revenue": -50.0,
                "invoice_date": pd.Timestamp("2011-01-10 00:00:00"),  # At T -> must be ignored
                "customer_id": 2,
                "country": "France",
            },
        ]
    )


def test_no_leakage_from_at_or_after_snapshot() -> None:
    """Features at T must be invariant to any transactions or returns at or after T."""
    t = pd.Timestamp("2011-01-10")
    tx = _make_sample_transactions()
    ret = _make_sample_returns()

    feats_full = build_snapshot_features(tx, ret, t).sort_values("customer_id").reset_index(drop=True)
    feats_truncated = (
        build_snapshot_features(
            tx[tx["invoice_date"] < t],
            ret[ret["invoice_date"] < t],
            t,
        )
        .sort_values("customer_id")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(feats_full, feats_truncated)

    # Check exact hand-computed values for Customer 1 (ignoring the £500 invoice at T)
    c1 = feats_full.loc[feats_full["customer_id"] == 1].iloc[0]
    assert c1["frequency_30d"] == 2
    assert c1["monetary_90d"] == pytest.approx(50.0)
    assert c1["avg_order_value"] == pytest.approx(25.0)
    assert c1["recency_days"] == pytest.approx(9.5)
    assert c1["avg_days_between_orders"] == pytest.approx(20.0 + 2 / 24)
    assert c1["unique_products"] == 2
    assert c1["return_rate"] == pytest.approx(1 / 3)
    assert c1["is_uk"] == 1

    # Check Customer 2 (return at T must be ignored, one-time buyer gap is NaN)
    c2 = feats_full.loc[feats_full["customer_id"] == 2].iloc[0]
    assert c2["return_rate"] == pytest.approx(0.0)
    assert np.isnan(c2["avg_days_between_orders"])
    assert c2["recency_days"] == pytest.approx(60.0)
    assert c2["recency_vs_usual_gap"] == pytest.approx(60.0 / 90.0)
    assert c2["is_uk"] == 0
    assert c2["avg_90d_spend"] == pytest.approx(50.0)


def test_excludes_customers_with_zero_prior_purchases() -> None:
    """Customers whose first purchase is at or after T must not appear in snapshot T."""
    t = pd.Timestamp("2011-01-10")
    tx = _make_sample_transactions()
    feats = build_snapshot_features(tx, _make_sample_returns(), t)
    assert set(feats["customer_id"]) == {1, 2}
    assert 3 not in set(feats["customer_id"])


def test_churn_label_boundaries() -> None:
    """Churn is 0 if purchase in [T, T+90d), and 1 if only outside [T, T+90d)."""
    t = pd.Timestamp("2011-01-10")
    tx = _make_sample_transactions()
    labels = compute_churn_labels(tx, [1, 2], snapshot_date=t, horizon_days=90)
    # Customer 1 bought exactly at T -> active (churn = 0)
    # Customer 2 bought only at T + 90 days (exclusive upper bound) -> churn = 1
    assert list(labels) == [0, 1]
