"""Helpers to clean and score user-uploaded transaction CSV files (INR & GBP)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_prep import clean_transactions
from src.features import DEFAULT_ONE_TIME_GAP_DAYS, FEATURE_COLUMNS
from src.train import assign_risk_band, build_customer_monthly, score_snapshot_customers

INR_PER_GBP = 105.0

REQUIRED_UPLOAD_COLUMNS: tuple[str, ...] = (
    "Invoice",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
)


def build_sample_transactions_csv() -> bytes:
    """Return a realistic Indian retail sample CSV (prices in INR) for testing uploads."""
    rows = [
        # Customer 101 (Mumbai, India): Loyal regular buyer in INR
        ("INV-500101", "IND-TEA-01", 4, "2025-07-05 10:15:00", 1250.0, 101, "India"),
        ("INV-500102", "IND-SPICE-02", 2, "2025-08-10 14:20:00", 1500.0, 101, "India"),
        ("INV-500103", "IND-GIFT-03", 6, "2025-09-18 11:05:00", 1000.0, 101, "India"),
        ("INV-500104", "IND-TEA-01", 5, "2025-10-22 16:40:00", 1250.0, 101, "India"),
        ("INV-500105", "IND-DECOR-04", 3, "2025-11-28 09:30:00", 2000.0, 101, "India"),
        # Customer 102 (Bengaluru, India): High-value buyer who drifted away
        ("INV-500201", "IND-BULK-10", 10, "2025-04-02 12:00:00", 4500.0, 102, "India"),
        ("INV-500202", "IND-BULK-10", 12, "2025-05-14 15:10:00", 4500.0, 102, "India"),
        ("INV-500203", "IND-HAMPER-12", 20, "2025-06-20 13:45:00", 2500.0, 102, "India"),
        ("C-500204", "IND-HAMPER-12", -2, "2025-06-25 10:00:00", 2500.0, 102, "India"),
        # Customer 103 (UAE export buyer): Mid-tier slowing pace
        ("INV-500301", "IND-CRAFT-08", 8, "2025-05-10 09:15:00", 1800.0, 103, "UAE"),
        ("INV-500302", "IND-DECOR-04", 5, "2025-07-12 11:25:00", 2200.0, 103, "UAE"),
        ("INV-500303", "IND-CRAFT-08", 4, "2025-09-01 14:00:00", 1800.0, 103, "UAE"),
        # Customer 104 (Singapore export buyer): One-time shopper 5 months ago
        ("INV-500401", "IND-TEXTILE-05", 12, "2025-07-01 16:00:00", 1500.0, 104, "Singapore"),
        # Customer 105 (Delhi, India): Recent repeat buyer
        ("INV-500501", "IND-OFFICE-07", 6, "2025-10-01 10:00:00", 1400.0, 105, "India"),
        ("INV-500502", "IND-OFFICE-09", 8, "2025-11-20 15:30:00", 1600.0, 105, "India"),
        # Customer 106 (Pune, India): High spend, inactive for 4 months
        ("INV-500601", "IND-BULK-10", 15, "2025-06-05 11:30:00", 3000.0, 106, "India"),
        ("INV-500602", "IND-TEA-01", 10, "2025-07-28 14:50:00", 2800.0, 106, "India"),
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
        "Country": ("country", "city", "region", "market"),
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
    currency: str = "INR",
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
        mapped["Country"] = raw_df[country_col].fillna("India").astype("string")
    else:
        mapped["Country"] = pd.Series(["India"] * len(raw_df), dtype="string")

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

    # Scale INR monetary columns to GBP-equivalent only for model inference, keeping display values in INR
    scale = INR_PER_GBP if currency == "INR" else 1.0
    tx_model = purchases.copy()
    tx_model["price"] = tx_model["price"] / scale
    tx_model["revenue"] = tx_model["revenue"] / scale

    # Map domestic market ("India") to the domestic indicator used during training
    orig_countries = (
        purchases.sort_values("invoice_date")
        .groupby("customer_id")["country"]
        .last()
    )
    if currency == "INR":
        tx_model["country"] = tx_model["country"].replace({"India": "United Kingdom"})

    scored = score_snapshot_customers(
        transactions=tx_model,
        returns=returns,
        snapshot_date=snapshot_date,
        model_bundle=model_bundle,
    )
    if scored.empty:
        raise ValueError("No active customers found within 365 days of the latest invoice date.")

    if scale != 1.0:
        money_cols = [
            "monetary_90d",
            "monetary_365d",
            "avg_order_value",
            "avg_90d_spend",
            "revenue_at_risk",
            "capped_avg_90d_spend",
            "capped_revenue_at_risk",
        ]
        for col in money_cols:
            if col in scored.columns:
                scored[col] = scored[col] * scale

    scored["country"] = scored["customer_id"].map(orig_countries)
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
    is_domestic: bool,
    model_bundle: dict[str, Any],
    currency: str = "INR",
) -> dict[str, Any]:
    """Compute consistent model features for one customer and return prediction in INR or GBP."""
    scale = INR_PER_GBP if currency == "INR" else 1.0

    freq_90 = max(0, int(orders_last_90d))
    freq_prev_90 = max(0, int(orders_prev_90d))
    freq_180 = freq_90 + freq_prev_90
    freq_365 = max(1, freq_180 + max(0, int(orders_6_to_12m_ago)))
    freq_30 = freq_90 if recency_days <= 30 else 0

    tenure_days = max(float(recency_days), float(tenure_months) * 30.0)
    aov_display = float(avg_order_value)
    monetary_90_display = float(freq_90) * aov_display
    monetary_365_display = float(freq_365) * aov_display

    if freq_365 >= 2:
        span_days = max(1.0, tenure_days - float(recency_days))
        avg_gap = span_days / (freq_365 - 1.0)
        recency_vs_gap = float(recency_days) / max(avg_gap, 1.0)
    else:
        avg_gap = np.nan
        recency_vs_gap = float(recency_days) / DEFAULT_ONE_TIME_GAP_DAYS

    effective_tenure = float(np.clip(tenure_days, 90.0, 365.0))
    avg_90d_spend_display = monetary_365_display / effective_tenure * 90.0

    model_features: dict[str, Any] = {
        "recency_days": float(recency_days),
        "frequency_30d": int(freq_30),
        "frequency_90d": int(freq_90),
        "frequency_180d": int(freq_180),
        "frequency_365d": int(freq_365),
        "monetary_90d": monetary_90_display / scale,
        "monetary_365d": monetary_365_display / scale,
        "avg_order_value": aov_display / scale,
        "tenure_days": tenure_days,
        "avg_days_between_orders": avg_gap,
        "recency_vs_usual_gap": recency_vs_gap,
        "order_trend": int(freq_90 - freq_prev_90),
        "return_rate": float(return_rate_pct) / 100.0,
        "unique_products": int(unique_products),
        "is_uk": 1 if is_domestic else 0,
    }

    x_df = pd.DataFrame([model_features])[model_bundle.get("feature_columns", FEATURE_COLUMNS)]
    raw_prob = float(model_bundle["model"].predict_proba(x_df)[:, 1][0])
    calibrator = model_bundle.get("calibrator")
    prob = float(np.clip(calibrator.predict([raw_prob])[0], 0.0, 1.0)) if calibrator else raw_prob

    result = dict(model_features)
    result["monetary_90d"] = monetary_90_display
    result["monetary_365d"] = monetary_365_display
    result["avg_order_value"] = aov_display
    result["avg_90d_spend"] = avg_90d_spend_display
    result["churn_probability"] = prob
    result["revenue_at_risk"] = prob * avg_90d_spend_display
    result["risk_band"] = str(assign_risk_band(pd.Series([prob])).iloc[0])
    return result
