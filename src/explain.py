"""Plain-English heuristic explanations for individual customer churn predictions."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

HEURISTIC_DISCLAIMER = (
    "Heuristic explanations based on simple rules vs. typical customer values — "
    "these are descriptive signals, not causal proof."
)


def compute_typical_benchmarks(scored_df: pd.DataFrame) -> dict[str, float]:
    """Compute typical (median) feature benchmarks across scored customers."""
    if scored_df.empty:
        return {
            "recency_days": 60.0,
            "frequency_90d": 1.0,
            "frequency_365d": 3.0,
            "monetary_90d": 300.0,
            "unique_products": 20.0,
            "return_rate": 0.0,
            "avg_order_value": 250.0,
        }

    return {
        "recency_days": float(scored_df["recency_days"].median()),
        "frequency_90d": float(scored_df["frequency_90d"].median()),
        "frequency_365d": float(scored_df["frequency_365d"].median()),
        "monetary_90d": float(scored_df["monetary_90d"].median()),
        "unique_products": float(scored_df["unique_products"].median()),
        "return_rate": float(scored_df["return_rate"].median()),
        "avg_order_value": float(scored_df["avg_order_value"].median()),
    }


def _plural(count: float, singular: str, plural: str | None = None) -> str:
    """Format rounded integer count with singular/plural noun."""
    n = round(count)
    word = singular if n == 1 else (plural or f"{singular}s")
    return f"{n} {word}"


def generate_customer_reasons(
    row: Mapping[str, Any] | pd.Series,
    benchmarks: Mapping[str, float] | None = None,
    top_k: int = 3,
    currency_symbol: str = "₹",
    currency_scale: float = 1.0,
) -> list[str]:
    """Return top_k plain-English heuristic reasons comparing a customer to typical values."""
    bench = dict(benchmarks) if benchmarks is not None else compute_typical_benchmarks(pd.DataFrame())

    recency = float(row["recency_days"])
    freq_90 = float(row["frequency_90d"])
    freq_365 = float(row["frequency_365d"])
    mon_90 = float(row["monetary_90d"]) * currency_scale
    aov = float(row["avg_order_value"]) * currency_scale
    tenure = float(row["tenure_days"])
    order_trend = float(row["order_trend"])
    prev_90 = max(0.0, freq_90 - order_trend)
    return_rate = float(row["return_rate"])
    unique_prod = float(row["unique_products"])
    avg_gap = row.get("avg_days_between_orders", np.nan)
    has_gap = avg_gap is not None and not pd.isna(avg_gap)
    gap_ratio = float(row["recency_vs_usual_gap"])
    prob = float(row.get("churn_probability", 0.5))
    high_risk = prob >= 0.45

    # Each candidate is (priority_score, reason_text)
    candidates: list[tuple[float, str]] = []

    # 1. Recency vs usual buying gap
    if has_gap:
        avg_gap_val = float(avg_gap)
        if gap_ratio >= 1.4:
            score = (3.0 if high_risk else 1.2) + min(gap_ratio, 5.0) * 0.3
            candidates.append(
                (
                    score,
                    f"Last purchase was {_plural(recency, 'day')} ago; this customer usually buys every {_plural(avg_gap_val, 'day')}.",
                )
            )
        elif gap_ratio <= 0.9:
            score = (3.0 if not high_risk else 0.8) + (1.0 - gap_ratio)
            candidates.append(
                (
                    score,
                    f"Last purchase was {_plural(recency, 'day')} ago, sooner than their usual {avg_gap_val:.0f}-day cycle.",
                )
            )
        else:
            candidates.append(
                (
                    1.5,
                    f"Last purchase was {_plural(recency, 'day')} ago, close to their usual {avg_gap_val:.0f}-day gap.",
                )
            )
    else:
        typ_rec = bench["recency_days"]
        if recency >= typ_rec:
            score = 3.2 if high_risk else 1.0
            candidates.append(
                (
                    score,
                    f"Only 1 purchase on record, {_plural(recency, 'day')} ago (typical active customer bought {_plural(typ_rec, 'day')} ago).",
                )
            )
        else:
            score = 2.6 if not high_risk else 1.2
            candidates.append(
                (
                    score,
                    f"Recent first-time buyer ({_plural(recency, 'day')} ago), with no repeat order yet.",
                )
            )

    # 2. Recent 90-day activity
    typ_f90 = bench["frequency_90d"]
    if freq_90 == 0:
        score = 3.1 if high_risk else 0.9
        candidates.append(
            (
                score,
                f"No orders in the last 90 days (typical customer placed {_plural(typ_f90, 'order')} in 90 days).",
            )
        )
    elif freq_90 >= max(2.0, typ_f90 * 1.5):
        score = 3.1 if not high_risk else 0.7
        candidates.append(
            (
                score,
                f"Active recently with {_plural(freq_90, 'order')} in the last 90 days (typical: {typ_f90:.0f}).",
            )
        )

    # 3. Order momentum (last 90d vs prior 90d)
    if order_trend <= -1:
        score = (2.8 if high_risk else 1.0) + min(abs(order_trend), 5.0) * 0.15
        candidates.append(
            (
                score,
                f"Buying pace slowed: {_plural(freq_90, 'order')} in the last 90 days vs. {prev_90:.0f} in the 90 days before.",
            )
        )
    elif order_trend >= 1:
        score = (2.8 if not high_risk else 0.6) + min(order_trend, 5.0) * 0.15
        candidates.append(
            (
                score,
                f"Buying pace picked up: {_plural(freq_90, 'order')} in the last 90 days vs. {prev_90:.0f} in the 90 days before.",
            )
        )

    # 4. 365-day repeat habit
    typ_f365 = bench["frequency_365d"]
    if freq_365 <= 1:
        score = 2.5 if high_risk else 0.8
        candidates.append(
            (
                score,
                f"Thin purchase history: {_plural(freq_365, 'order')} in the past 365 days (typical customer: {typ_f365:.0f}).",
            )
        )
    elif freq_365 >= max(5.0, typ_f365 * 1.5):
        score = 2.5 if not high_risk else 0.7
        candidates.append(
            (
                score,
                f"Strong repeat habit with {_plural(freq_365, 'order')} over the past 365 days (typical: {typ_f365:.0f}).",
            )
        )

    # 5. Return rate
    typ_ret = bench["return_rate"]
    if return_rate >= 0.15:
        score = 2.2 if high_risk else 1.0
        candidates.append(
            (
                score,
                f"Higher return rate than usual: {return_rate:.0%} of invoices were returns (typical: {typ_ret:.0%}).",
            )
        )

    # 6. Product variety
    typ_prod = bench["unique_products"]
    if unique_prod <= max(3.0, typ_prod * 0.35):
        score = 1.9 if high_risk else 0.6
        candidates.append(
            (
                score,
                f"Bought only {_plural(unique_prod, 'distinct product')} (typical customer tries {typ_prod:.0f}).",
            )
        )
    elif unique_prod >= max(30.0, typ_prod * 1.5):
        score = 1.9 if not high_risk else 0.5
        candidates.append(
            (
                score,
                f"Broad product mix: bought {_plural(unique_prod, 'distinct product')} (typical: {typ_prod:.0f}).",
            )
        )

    # 7. Fallbacks so we always return top_k distinct reasons
    typ_mon90 = bench["monetary_90d"] * currency_scale
    candidates.append(
        (
            0.4,
            f"Spent {currency_symbol}{mon_90:,.0f} in the last 90 days (typical customer: {currency_symbol}{typ_mon90:,.0f}); average order is {currency_symbol}{aov:,.0f}.",
        )
    )
    candidates.append(
        (
            0.3,
            f"Customer tenure is {_plural(tenure, 'day')} with {_plural(freq_365, 'order')} in the last year.",
        )
    )
    candidates.append(
        (
            0.2,
            f"Recency stands at {_plural(recency, 'day')} vs. a typical customer recency of {_plural(bench['recency_days'], 'day')}.",
        )
    )

    candidates.sort(key=lambda item: item[0], reverse=True)
    seen: set[str] = set()
    reasons: list[str] = []
    for _, text in candidates:
        if text not in seen:
            seen.add(text)
            reasons.append(text)
        if len(reasons) == top_k:
            break
    return reasons
