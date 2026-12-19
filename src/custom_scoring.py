"""Helpers to clean and score user-uploaded transaction CSV files."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_prep import clean_transactions
from src.features import DEFAULT_ONE_TIME_GAP_DAYS, FEATURE_COLUMNS
from src.train import assign_risk_band, build_customer_monthly, score_snapshot_customers

REQUIRED_UPLOAD_COLUMNS: tuple[str, ...] = (
    "Invoice",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
)


def build_sample_transactions_csv() -> bytes:
    """Return a realistic multi-customer sample CSV for testing the Upload CSV flow."""
    rows = [
        # Customer 101: Loyal regular (frequent recent orders)
        ("500101", "85123A", 4, "2025-07-05 10:15:00", 12.50, 101, "United Kingdom"),
        ("500102", "71053", 2, "2025-08-10 14:20:00", 15.00, 101, "United Kingdom"),
        ("500103", "84406B", 6, "2025-09-18 11:05:00", 10.00, 101, "United Kingdom"),
        ("500104", "85123A", 5, "2025-10-22 16:40:00", 12.50, 101, "United Kingdom"),
        ("500105", "22752", 3, "2025-11-28 09:30:00", 20.00, 101, "United Kingdom"),
        # Customer 102: High-value buyer who suddenly went quiet (top win-back target)
        ("500201", "22423", 10, "2025-04-02 12:00:00", 45.00, 102, "United Kingdom"),
        ("500202", "22423", 12, "2025-05-14 15:10:00", 45.00, 102, "United Kingdom"),
        ("500203", "47566", 20, "2025-06-20 13:45:00", 25.00, 102, "United Kingdom"),
        ("C500204", "47566", -2, "2025-06-25 10:00:00", 25.00, 102, "United Kingdom"),
        # Customer 103: Mid-tier international buyer with slowing pace
        ("500301", "84879", 8, "2025-05-10 09:15:00", 18.00, 103, "Germany"),
        ("500302", "22752", 5, "2025-07-12 11:25:00", 22.00, 103, "Germany"),
        ("500303", "84879", 4, "2025-09-01 14:00:00", 18.00, 103, "Germany"),
        # Customer 104: One-time buyer 5 months ago
        ("500401", "21212", 12, "2025-07-01 16:00:00", 15.00, 104, "France"),
        # Customer 105: Recent repeat buyer
        ("500501", "20725", 6, "2025-10-01 10:00:00", 14.00, 105, "United Kingdom"),
        ("500502", "20727", 8, "2025-11-20 15:30:00", 16.00, 105, "United Kingdom"),
        # Customer 106: High spend, drifted 4 months ago
        ("500601", "22423", 15, "2025-06-05 11:30:00", 30.00, 106, "United Kingdom"),
        ("500602", "85123A", 10, "2025-07-28 14:50:00", 28.00, 106, "United Kingdom"),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "Invoice",
            "StockCode",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID",
            "Country",
        ],
    )
    return df.to_csv(index=False).encode("utf-8")


def guess_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Best-effort case-insensitive match from uploaded headers to expected columns."""
    lower_lookup = {col.strip().lower().replace("_", " "): col for col in columns}
    aliases: dict[str, tuple[str, ...]] = {
        "Invoice": ("invoice", "invoice no", "invoiceno", "order id", "orderid"),
        "StockCode": ("stockcode", "stock code", "sku", "product id", "productid"),
        "Quantity": ("quantity", "qty", "units"),
        "InvoiceDate": ("invoicedate", "invoice date", "order date", "orderdate", "date"),
        "Price": ("price", "unit price", "unitprice", "amount"),
        "Customer ID": ("customer id", "customerid", "cust id", "user id", "userid"),
        "Country": ("country", "region", "market"),
    }
    mapping: dict[str, str | None] = {}
    for target, candidates in aliases.items():
        found = None
        for alias in candidates:
            if alias in lower_lookup:
                found = lower_lookup[alias]
                break
        mapping[target] = found
    return mapping


def score_uploaded_dataframe(
    raw_df: pd.DataFrame,
    column_map: dict[str, str | None],
    model_bundle: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], pd.Timestamp]:
    """Clean an uploaded DataFrame, score active 365d customers, and build monthly timelines."""
    missing_targets = [col for col in REQUIRED_UPLOAD_COLUMNS if not column_map.get(col)]
    if missing_targets:
        raise ValueError(f"Please map required columns: {', '.join(missing_targets)}")

    mapped = pd.DataFrame()
    for target in REQUIRED_UPLOAD_COLUMNS:
        src_col = str(column_map[target])
        mapped[target] = raw_df[src_col]

    country_col = column_map.get("Country")
    if country_col and country_col in raw_df.columns:
        mapped["Country"] = raw_df[country_col].fillna("Unknown").astype("string")
    else:
        mapped["Country"] = pd.Series(["United Kingdom"] * len(raw_df), dtype="string")

    mapped["Quantity"] = pd.to_numeric(mapped["Quantity"], errors="coerce")
    mapped["Price"] = pd.to_numeric(mapped["Price"], errors="coerce")
    mapped["Customer ID"] = pd.to_numeric(mapped["Customer ID"], errors="coerce")
    mapped = mapped.dropna(subset=["Quantity", "Price"])

    purchases, returns, cleaning_stats = clean_transactions(mapped)
    if purchases.empty:
        raise ValueError(
            "No valid purchase rows remained after cleaning (check Customer ID, Price > 0, Quantity > 0, and InvoiceDate)."
        )

    snapshot_date = purchases["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    scored = score_snapshot_customers(
        transactions=purchases,
        returns=returns,
        snapshot_date=snapshot_date,
        model_bundle=model_bundle,
    )
    if scored.empty:
        raise ValueError("No active customers found within 365 days of the latest invoice date.")

    monthly = build_customer_monthly(purchases)
    return scored, monthly, cleaning_stats, snapshot_date


def predict_single_customer(
    *,
    recency_days: float,
    orders_last_90d: int,
    orders_prev_90d: int,
    orders_6_to_12m_ago: int,
    avg_order_value: float,
    tenure_months: float,
    unique_products: int,
    return_rate_pct: float,
    is_uk: bool,
    model_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Compute consistent model features for one hypothetical customer and return prediction."""
    import numpy as np

    freq_90 = max(0, int(orders_last_90d))
    freq_prev_90 = max(0, int(orders_prev_90d))
    freq_180 = freq_90 + freq_prev_90
    freq_365 = max(1, freq_180 + max(0, int(orders_6_to_12m_ago)))
    freq_30 = freq_90 if recency_days <= 30 else 0

    tenure_days = max(float(recency_days), float(tenure_months) * 30.0)
    monetary_90 = float(freq_90) * float(avg_order_value)
    monetary_365 = float(freq_365) * float(avg_order_value)

    if freq_365 >= 2:
        span_days = max(1.0, tenure_days - float(recency_days))
        avg_gap = span_days / (freq_365 - 1.0)
        recency_vs_gap = float(recency_days) / max(avg_gap, 1.0)
    else:
        avg_gap = np.nan
        recency_vs_gap = float(recency_days) / DEFAULT_ONE_TIME_GAP_DAYS

    effective_tenure = float(np.clip(tenure_days, 90.0, 365.0))
    avg_90d_spend = monetary_365 / effective_tenure * 90.0

    row_dict: dict[str, Any] = {
        "recency_days": float(recency_days),
        "frequency_30d": int(freq_30),
        "frequency_90d": int(freq_90),
        "frequency_180d": int(freq_180),
        "frequency_365d": int(freq_365),
        "monetary_90d": monetary_90,
        "monetary_365d": monetary_365,
        "avg_order_value": float(avg_order_value),
        "tenure_days": tenure_days,
        "avg_days_between_orders": avg_gap,
        "recency_vs_usual_gap": recency_vs_gap,
        "order_trend": int(freq_90 - freq_prev_90),
        "return_rate": float(return_rate_pct) / 100.0,
        "unique_products": int(unique_products),
        "is_uk": 1 if is_uk else 0,
        "avg_90d_spend": avg_90d_spend,
    }

    x_df = pd.DataFrame([row_dict])[model_bundle.get("feature_columns", FEATURE_COLUMNS)]
    raw_prob = float(model_bundle["model"].predict_proba(x_df)[:, 1][0])
    calibrator = model_bundle.get("calibrator")
    prob = float(np.clip(calibrator.predict([raw_prob])[0], 0.0, 1.0)) if calibrator else raw_prob

    row_dict["churn_probability"] = prob
    row_dict["revenue_at_risk"] = prob * avg_90d_spend
    row_dict["risk_band"] = str(assign_risk_band(pd.Series([prob])).iloc[0])
    return row_dict

