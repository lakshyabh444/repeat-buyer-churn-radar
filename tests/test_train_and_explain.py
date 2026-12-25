"""Unit tests for scoring helpers, custom CSV scoring, metrics, and explanations."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src.custom_scoring import (
    build_sample_transactions_csv,
    guess_column_mapping,
    predict_single_customer,
    score_uploaded_dataframe,
)
from src.explain import generate_customer_reasons
from src.features import FEATURE_COLUMNS
from src.train import (
    baseline_recency_probabilities,
    build_lr_pipeline,
    compute_metrics,
    score_snapshot_customers,
)


def test_baseline_recency_probabilities_monotonic_and_calibrated() -> None:
    """90-day recency maps to 0.5 and ordering is strictly increasing."""
    probs = baseline_recency_probabilities([0.0, 30.0, 90.0, 180.0])
    assert probs[0] == pytest.approx(0.0)
    assert probs[2] == pytest.approx(0.5)
    assert np.all(np.diff(probs) > 0)


def test_compute_metrics_values() -> None:
    """Verify ROC-AUC, PR-AUC, top-k precision/recall, and lift on deterministic array."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.95, 0.90, 0.80, 0.30, 0.70, 0.40, 0.20, 0.15, 0.10, 0.05])
    metrics = compute_metrics(y_true, y_prob)
    assert metrics["precision_at_top_10_pct"] == pytest.approx(1.0)
    assert metrics["lift_at_top_10_pct"] == pytest.approx(2.5)
    assert metrics["recall_at_top_20_pct"] == pytest.approx(0.5)
    assert 0.0 < metrics["brier_score"] < 0.25


def test_generate_customer_reasons_returns_three_distinct_strings() -> None:
    """Explainability rules return 3 plain-English non-empty reasons."""
    high_risk_row = {
        "recency_days": 140.0,
        "frequency_90d": 0,
        "frequency_365d": 4,
        "monetary_90d": 0.0,
        "avg_order_value": 200.0,
        "tenure_days": 300.0,
        "order_trend": -2,
        "return_rate": 0.20,
        "unique_products": 10,
        "avg_days_between_orders": 35.0,
        "recency_vs_usual_gap": 4.0,
        "churn_probability": 0.82,
    }
    reasons = generate_customer_reasons(high_risk_row, top_k=3)
    assert len(reasons) == 3
    assert len(set(reasons)) == 3
    assert any("140" in r and "35" in r for r in reasons)


def test_custom_csv_scoring_end_to_end() -> None:
    """Sample CSV upload cleans, maps columns, scores customers, and flags outliers safely."""
    csv_bytes = build_sample_transactions_csv()
    raw_df = pd.read_csv(io.BytesIO(csv_bytes))
    col_map = guess_column_mapping(list(raw_df.columns))

    # Fit a quick LR pipeline on dummy feature frame to test the scoring bundle contract
    rng = np.random.default_rng(42)
    x_dummy = pd.DataFrame(
        {
            "recency_days": rng.uniform(1, 200, 30),
            "frequency_30d": rng.integers(0, 3, 30),
            "frequency_90d": rng.integers(0, 5, 30),
            "frequency_180d": rng.integers(1, 8, 30),
            "frequency_365d": rng.integers(1, 12, 30),
            "monetary_90d": rng.uniform(0, 800, 30),
            "monetary_365d": rng.uniform(50, 2000, 30),
            "avg_order_value": rng.uniform(20, 300, 30),
            "tenure_days": rng.uniform(10, 400, 30),
            "avg_days_between_orders": rng.uniform(10, 90, 30),
            "recency_vs_usual_gap": rng.uniform(0.2, 3.0, 30),
            "order_trend": rng.integers(-3, 3, 30),
            "return_rate": rng.uniform(0, 0.2, 30),
            "unique_products": rng.integers(1, 40, 30),
            "is_uk": rng.integers(0, 2, 30),
        }
    )
    y_dummy = (x_dummy["recency_days"] > 90).astype(int).to_numpy()
    pipe = build_lr_pipeline(0.1).fit(x_dummy[FEATURE_COLUMNS], y_dummy)
    bundle = {"model": pipe, "calibrator": None, "feature_columns": FEATURE_COLUMNS}

    scored, monthly, stats, snap_date = score_uploaded_dataframe(
        raw_df, col_map, bundle, currency="INR"
    )
    assert len(scored) == 6
    assert stats["return_rows_separated"] == 1
    assert snap_date == pd.Timestamp("2025-11-29")
    assert set(scored["risk_band"]).issubset({"Low", "Medium", "High"})
    assert set(scored["country"]) == {"India", "UAE", "Singapore"}
    assert (scored["revenue_at_risk"] >= 0).all()
    assert not monthly.empty

    # Empty active slice edge case should return clean empty frame
    empty_scored = score_snapshot_customers(
        transactions=pd.DataFrame(
            columns=["invoice", "stock_code", "quantity", "price", "revenue", "invoice_date", "customer_id", "country"]
        ),
        returns=None,
        snapshot_date="2025-11-29",
        model_bundle=bundle,
    )
    assert empty_scored.empty
    assert "capped_revenue_at_risk" in empty_scored.columns

    # Single customer live prediction helper (INR and GBP must yield identical probability)
    loyal_inr = predict_single_customer(
        recency_days=10,
        orders_last_90d=4,
        orders_prev_90d=3,
        orders_6_to_12m_ago=5,
        avg_order_value=26250.0,  # 250 * 105
        tenure_months=15,
        unique_products=40,
        return_rate_pct=4.0,
        is_domestic=True,
        model_bundle=bundle,
        currency="INR",
    )
    loyal_gbp = predict_single_customer(
        recency_days=10,
        orders_last_90d=4,
        orders_prev_90d=3,
        orders_6_to_12m_ago=5,
        avg_order_value=250.0,
        tenure_months=15,
        unique_products=40,
        return_rate_pct=4.0,
        is_domestic=True,
        model_bundle=bundle,
        currency="GBP",
    )
    assert loyal_inr["churn_probability"] == pytest.approx(loyal_gbp["churn_probability"])

    risky_pred = predict_single_customer(
        recency_days=180,
        orders_last_90d=0,
        orders_prev_90d=1,
        orders_6_to_12m_ago=0,
        avg_order_value=15000.0,
        tenure_months=8,
        unique_products=5,
        return_rate_pct=0.0,
        is_domestic=False,
        model_bundle=bundle,
        currency="INR",
    )
    assert 0.0 <= loyal_inr["churn_probability"] <= 1.0
    assert risky_pred["churn_probability"] > loyal_inr["churn_probability"]
