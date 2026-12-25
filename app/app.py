"""Repeat-Buyer Churn Radar Streamlit application (6 pages, INR & GBP support)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Refresh local src modules on Streamlit Cloud hot-reload after git pull
for _mod_name in (
    "src.data_prep",
    "src.features",
    "src.train",
    "src.explain",
    "src.custom_scoring",
):
    if _mod_name in sys.modules:
        importlib.reload(sys.modules[_mod_name])

from src.custom_scoring import (  # noqa: E402
    INR_PER_GBP,
    REQUIRED_UPLOAD_COLUMNS,
    build_sample_transactions_csv,
    guess_column_mapping,
    predict_single_customer,
    score_uploaded_dataframe,
)
from src.explain import (  # noqa: E402
    HEURISTIC_DISCLAIMER,
    compute_typical_benchmarks,
    generate_customer_reasons,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

RISK_BAND_ORDER = ["Low", "Medium", "High"]
RISK_BAND_COLORS = {"Low": "#2E8B57", "Medium": "#E69F00", "High": "#D55E00"}


@st.cache_data
def load_scored_customers() -> pd.DataFrame:
    """Load scored active customers parquet."""
    path = PROCESSED_DIR / "scored_customers.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python run_pipeline.py` first to generate processed outputs."
        )
    return pd.read_parquet(path)


@st.cache_data
def load_customer_monthly() -> pd.DataFrame:
    """Load monthly customer order and revenue timeline parquet."""
    path = PROCESSED_DIR / "customer_monthly.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python run_pipeline.py` first to generate processed outputs."
        )
    return pd.read_parquet(path)


@st.cache_data
def load_metrics() -> dict:
    """Load evaluation and scoring summary metrics JSON."""
    path = REPORTS_DIR / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python run_pipeline.py` first to generate reports."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    """Load validation permutation feature importance CSV."""
    path = REPORTS_DIR / "feature_importance.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python run_pipeline.py` first to generate feature importances."
        )
    return pd.read_csv(path)


@st.cache_resource
def load_model_bundle() -> dict:
    """Load saved joblib model bundle for metadata and custom CSV scoring."""
    path = MODELS_DIR / "churn_model.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python run_pipeline.py` first to train and save the model."
        )
    return joblib.load(path)


def render_overview(
    scored: pd.DataFrame,
    metrics: dict,
    sym: str,
    scale: float,
) -> None:
    """Render Page 1: Executive KPI overview and revenue at risk by risk band."""
    st.title("Repeat-Buyer Churn Radar")
    st.caption(
        "Predict which online store customers are likely to buy nothing in the next 90 days, "
        "and rank who to win back first by expected revenue at risk."
    )

    conv_note = (
        f"converted from GBP to INR at `₹{INR_PER_GBP:.0f}/£` for Indian businesses"
        if scale != 1.0
        else "shown in original GBP (`£`)"
    )
    st.info(
        f"**What you are seeing right now:** A live benchmark built from **4,261 real, anonymized customers** "
        f"of the UCI Online Retail II store ({conv_note}).\n\n"
        "👉 **Test with your own Indian Rupee data:** Open **Live predictor** in the left menu to enter "
        "custom `₹` numbers, or **Upload your CSV** to score your own store's order spreadsheet."
    )

    has_cap = "capped_revenue_at_risk" in scored.columns
    cap_outliers = (
        st.checkbox(
            "Cap wholesale outliers at 99th percentile",
            value=False,
            help="Prevents a few giant B2B bulk buyers from skewing total revenue at risk.",
        )
        if has_cap
        else False
    )

    risk_col = "capped_revenue_at_risk" if (cap_outliers and has_cap) else "revenue_at_risk"

    summary = metrics["scoring_summary"]
    sel_test = metrics["selected_test_metrics"]
    total_risk = float(scored[risk_col].sum()) * scale

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Active Customers Scored",
        f"{summary['customers_scored']:,}",
        help="Customers who bought at least once in the last 365 days.",
    )
    c2.metric(
        "Predicted Churn Rate",
        f"{summary['predicted_churn_rate_ge_50pct']:.1%}",
        help="Share of scored customers with >= 50% predicted probability of zero orders in the next 90 days.",
    )
    c3.metric(
        "Total 90-Day Revenue at Risk" + (" (Capped)" if cap_outliers else ""),
        f"{sym}{total_risk:,.0f}",
        help="Sum of (churn probability x typical 90-day spend) across all scored customers.",
    )
    c4.metric(
        "Test Lift @ Top 10%",
        f"{sel_test['lift_at_top_10_pct']:.2f}x",
        help="How much better our top 10% riskiest list catches real churners compared to random outreach.",
    )

    if has_cap and int(scored["is_wholesale_outlier"].sum()) > 0:
        n_outliers = int(scored["is_wholesale_outlier"].sum())
        cap_val = float(scored["capped_avg_90d_spend"].max()) * scale
        st.caption(
            f"Note: {n_outliers} wholesale outlier account(s) exceed the 99th-percentile 90-day spend "
            f"({sym}{cap_val:,.0f}). Toggle the cap above to see retail-normalized totals."
        )

    st.subheader("Expected 90-Day Revenue at Risk by Risk Band")
    band_df = (
        scored.groupby("risk_band", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            revenue_at_risk=(risk_col, "sum"),
        )
    )
    band_df["revenue_at_risk"] = band_df["revenue_at_risk"] * scale
    band_df["risk_band"] = pd.Categorical(
        band_df["risk_band"], categories=RISK_BAND_ORDER, ordered=True
    )
    band_df = band_df.sort_values("risk_band")

    fig = px.bar(
        band_df,
        x="risk_band",
        y="revenue_at_risk",
        color="risk_band",
        color_discrete_map=RISK_BAND_COLORS,
        text="customers",
        labels={
            "risk_band": "Churn Risk Band (Low <30%, Medium 30–60%, High >=60%)",
            "revenue_at_risk": f"Expected Revenue at Risk ({sym})",
            "customers": "Customers",
        },
    )
    fig.update_traces(
        texttemplate="%{text:,} customers",
        textposition="outside",
        hovertemplate=f"<b>%{{x}} Risk</b><br>Revenue at risk: {sym}%{{y:,.0f}}<br>Customers: %{{text:,}}<extra></extra>",
    )
    fig.update_layout(showlegend=False, yaxis_tickprefix=sym, margin=dict(t=30, b=20))
    st.plotly_chart(fig, width="stretch")

    st.info(
        "Tip: Open **Win-back list** in the sidebar to filter high-value at-risk customers and "
        "export a prioritized outreach CSV."
    )


def render_live_predictor(
    scored: pd.DataFrame,
    model_bundle: dict,
    currency_code: str,
    sym: str,
    scale: float,
) -> None:
    """Render interactive what-if customer churn predictor powered by the trained model."""
    st.title("Live Customer Churn Predictor")
    st.caption(
        f"Test the model in {currency_code} ({sym}): pick a preset customer or adjust the sliders "
        "to predict 90-day churn probability, expected revenue at risk, and warning signs."
    )

    presets = {
        "Slipping VIP (Medium/High Risk)": {
            "recency": 135,
            "o90": 0,
            "oprev": 2,
            "oolder": 3,
            "aov_gbp": 420.0,
            "tenure": 12,
            "prod": 25,
            "ret": 5,
            "dom": True,
        },
        "Loyal Regular (Low Risk)": {
            "recency": 12,
            "o90": 4,
            "oprev": 3,
            "oolder": 5,
            "aov_gbp": 280.0,
            "tenure": 16,
            "prod": 48,
            "ret": 4,
            "dom": True,
        },
        "One-Time Shopper (High Risk)": {
            "recency": 160,
            "o90": 0,
            "oprev": 1,
            "oolder": 0,
            "aov_gbp": 140.0,
            "tenure": 6,
            "prod": 6,
            "ret": 0,
            "dom": False,
        },
    }

    preset_name = st.radio(
        "Quick-load a customer scenario:",
        options=list(presets.keys()),
        horizontal=True,
    )
    p = presets[preset_name]
    default_aov = round(p["aov_gbp"] * scale, -2 if scale > 1 else 0)

    col_in, col_out = st.columns([1.1, 1.0])
    with col_in:
        st.subheader("Customer Habits")
        recency = st.slider("Days since last purchase", 0, 365, p["recency"], key=f"rec_{preset_name}")
        c_a, c_b, c_c = st.columns(3)
        o90 = c_a.number_input("Orders (last 90d)", 0, 30, p["o90"], key=f"o90_{preset_name}")
        oprev = c_b.number_input("Orders (days 91–180)", 0, 30, p["oprev"], key=f"oprev_{preset_name}")
        oolder = c_c.number_input("Orders (days 181–365)", 0, 50, p["oolder"], key=f"oold_{preset_name}")

        c_d, c_e = st.columns(2)
        aov = c_d.number_input(
            f"Average order spend ({sym})",
            min_value=10.0 * scale,
            max_value=10000.0 * scale,
            value=float(default_aov),
            step=500.0 if scale > 1 else 25.0,
            key=f"aov_{preset_name}_{currency_code}",
        )
        tenure = c_e.slider("Months since first order", 1, 24, p["tenure"], key=f"ten_{preset_name}")

        c_f, c_g = st.columns(2)
        prod = c_f.slider("Distinct products bought", 1, 150, p["prod"], key=f"prod_{preset_name}")
        ret = c_g.slider("Return rate (%)", 0, 50, p["ret"], key=f"ret_{preset_name}")
        dom = st.checkbox(
            "Domestic customer (India / primary home market)",
            value=p["dom"],
            key=f"dom_{preset_name}",
        )

    result = predict_single_customer(
        recency_days=recency,
        orders_last_90d=int(o90),
        orders_prev_90d=int(oprev),
        orders_6_to_12m_ago=int(oolder),
        avg_order_value=float(aov),
        tenure_months=float(tenure),
        unique_products=int(prod),
        return_rate_pct=float(ret),
        is_domestic=dom,
        model_bundle=model_bundle,
        currency=currency_code,
    )
    prob = float(result["churn_probability"])

    with col_out:
        st.subheader("Predicted 90-Day Churn Risk")
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%"},
                title={"text": f"Risk Band: {result['risk_band']}"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {
                        "color": "#D55E00"
                        if prob >= 0.6
                        else ("#E69F00" if prob >= 0.3 else "#2E8B57")
                    },
                    "steps": [
                        {"range": [0, 30], "color": "#E8F5E9"},
                        {"range": [30, 60], "color": "#FFF8E1"},
                        {"range": [60, 100], "color": "#FDECEA"},
                    ],
                },
            )
        )
        gauge.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(gauge, width="stretch")

        m1, m2 = st.columns(2)
        m1.metric("Expected Revenue at Risk", f"{sym}{result['revenue_at_risk']:,.0f}")
        m2.metric("Typical 90-Day Spend", f"{sym}{result['avg_90d_spend']:,.0f}")

        st.markdown("**Top Signals Behind This Score**")
        st.caption(HEURISTIC_DISCLAIMER)
        benchmarks = compute_typical_benchmarks(scored)
        if scale != 1.0:
            benchmarks["monetary_90d"] *= scale
            benchmarks["avg_order_value"] *= scale
        for reason in generate_customer_reasons(
            result,
            benchmarks=benchmarks,
            top_k=3,
            currency_symbol=sym,
            currency_scale=1.0,
        ):
            st.markdown(f"- {reason}")


def render_winback_list(
    scored: pd.DataFrame,
    sym: str,
    scale: float,
) -> None:
    """Render filterable win-back priority table sorted by revenue at risk."""
    st.title("Win-Back Priority List")
    st.caption(
        "Customers sorted from highest to lowest expected 90-day revenue at risk "
        "(churn probability x typical 90-day spend)."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        min_prob = st.slider(
            "Minimum churn probability",
            min_value=0.0,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )
    with col2:
        max_spend = float(scored["avg_90d_spend"].quantile(0.99)) * scale
        min_value = st.number_input(
            f"Minimum typical 90-day spend ({sym})",
            min_value=0.0,
            max_value=max(1000.0 * scale, round(max_spend, -2)),
            value=10000.0 if scale > 1 else 100.0,
            step=2500.0 if scale > 1 else 50.0,
        )
    with col3:
        countries = ["All countries"] + sorted(scored["country"].dropna().unique().tolist())
        selected_country = st.selectbox("Country", options=countries, index=0)

    has_cap = "capped_revenue_at_risk" in scored.columns
    cap_outliers = (
        st.checkbox(
            "Cap wholesale outliers at 99th percentile",
            value=False,
            key="winback_cap_outliers",
            help="Ranks and sums using 99th-percentile capped spend so one bulk buyer doesn't dominate.",
        )
        if has_cap
        else False
    )

    spend_col = "capped_avg_90d_spend" if (cap_outliers and has_cap) else "avg_90d_spend"
    risk_col = "capped_revenue_at_risk" if (cap_outliers and has_cap) else "revenue_at_risk"

    working = scored.copy()
    working[spend_col] = working[spend_col] * scale
    working[risk_col] = working[risk_col] * scale

    filtered = working[
        (working["churn_probability"] >= min_prob) & (working[spend_col] >= min_value)
    ].copy()
    if selected_country != "All countries":
        filtered = filtered[filtered["country"] == selected_country]

    filtered = filtered.sort_values(risk_col, ascending=False).reset_index(drop=True)

    st.markdown(
        f"**{len(filtered):,} customers match** — combined expected revenue at risk: "
        f"**{sym}{filtered[risk_col].sum():,.0f}**"
    )

    display_cols = {
        "customer_id": "Customer ID",
        "country": "Country",
        "churn_probability": "Churn Probability",
        "risk_band": "Risk Band",
        spend_col: f"Typical 90d Spend ({sym})",
        risk_col: f"Revenue at Risk ({sym})",
        "recency_days": "Days Since Last Order",
        "frequency_90d": "Orders (Last 90d)",
        "frequency_365d": "Orders (Last 365d)",
    }
    if "is_wholesale_outlier" in filtered.columns:
        display_cols["is_wholesale_outlier"] = "Wholesale Outlier"
    view_df = filtered[list(display_cols.keys())].rename(columns=display_cols)

    st.dataframe(
        view_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Customer ID": st.column_config.NumberColumn(format="%d"),
            "Churn Probability": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="percent"
            ),
            f"Typical 90d Spend ({sym})": st.column_config.NumberColumn(format=f"{sym}%,.0f"),
            f"Revenue at Risk ({sym})": st.column_config.NumberColumn(format=f"{sym}%,.0f"),
            "Days Since Last Order": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    csv_bytes = view_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download filtered win-back list (CSV)",
        data=csv_bytes,
        file_name="winback_priority_list.csv",
        mime="text/csv",
    )


def render_customer_lookup(
    scored: pd.DataFrame,
    monthly: pd.DataFrame,
    sym: str,
    scale: float,
) -> None:
    """Render single-customer risk gauge, timeline, and heuristic explanations."""
    st.title("Customer Lookup")
    st.caption("Inspect any active customer's churn risk, order history, and plain-English signals.")

    benchmarks = compute_typical_benchmarks(scored)
    top_ids = scored.sort_values("revenue_at_risk", ascending=False)["customer_id"].head(15).tolist()
    default_id = int(top_ids[0]) if top_ids else int(scored["customer_id"].iloc[0])

    c_left, c_right = st.columns([1, 1])
    with c_left:
        customer_id = int(
            st.number_input(
                "Enter Customer ID",
                min_value=1,
                value=default_id,
                step=1,
                format="%d",
            )
        )
    with c_right:
        quick_pick = st.selectbox(
            "Or pick from top at-risk customers",
            options=["(Use entered ID)"] + [str(cid) for cid in top_ids],
            index=0,
        )
        if quick_pick != "(Use entered ID)":
            customer_id = int(quick_pick)

    match = scored[scored["customer_id"] == customer_id]
    if match.empty:
        st.warning(
            f"Customer ID {customer_id} was not found in the active 365-day scored list "
            "(they may not have purchased in the last 365 days)."
        )
        return

    row = match.iloc[0]
    prob = float(row["churn_probability"])

    left_col, right_col = st.columns([1, 1.3])
    with left_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%"},
                title={"text": f"Churn Risk — Customer {customer_id}"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {
                        "color": "#D55E00"
                        if prob >= 0.6
                        else ("#E69F00" if prob >= 0.3 else "#2E8B57")
                    },
                    "steps": [
                        {"range": [0, 30], "color": "#E8F5E9"},
                        {"range": [30, 60], "color": "#FFF8E1"},
                        {"range": [60, 100], "color": "#FDECEA"},
                    ],
                },
            )
        )
        gauge.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(gauge, width="stretch")
        st.progress(min(max(prob, 0.0), 1.0), text=f"Risk Band: {row['risk_band']} ({prob:.1%})")

    with right_col:
        m1, m2 = st.columns(2)
        m1.metric("Expected Revenue at Risk", f"{sym}{row['revenue_at_risk'] * scale:,.0f}")
        m2.metric("Typical 90-Day Spend", f"{sym}{row['avg_90d_spend'] * scale:,.0f}")
        m3, m4 = st.columns(2)
        rec_days = round(float(row["recency_days"]))
        m3.metric("Days Since Last Purchase", f"{rec_days} {'day' if rec_days == 1 else 'days'}")
        m4.metric("Orders (Last 365d)", f"{int(row['frequency_365d'])}")

        st.subheader("Why this risk score?")
        st.caption(HEURISTIC_DISCLAIMER)
        reasons = generate_customer_reasons(
            row,
            benchmarks=benchmarks,
            top_k=3,
            currency_symbol=sym,
            currency_scale=scale,
        )
        for reason in reasons:
            st.markdown(f"- {reason}")

    st.subheader("Monthly Purchase Timeline")
    cust_hist = monthly[monthly["customer_id"] == customer_id].sort_values("month").copy()
    if cust_hist.empty:
        st.info("No monthly purchase records available for this customer.")
    else:
        cust_hist["revenue"] = cust_hist["revenue"] * scale
        fig = px.bar(
            cust_hist,
            x="month",
            y="revenue",
            text="orders",
            labels={"month": "Month", "revenue": f"Monthly Spend ({sym})", "orders": "Orders"},
        )
        fig.update_traces(
            texttemplate="%{text} ord",
            textposition="outside",
            hovertemplate=f"<b>%{{x}}</b><br>Spend: {sym}%{{y:,.0f}}<br>Orders: %{{text}}<extra></extra>",
        )
        fig.update_layout(yaxis_tickprefix=sym, margin=dict(t=20, b=20))
        st.plotly_chart(fig, width="stretch")


def render_model_report(metrics: dict, importance_df: pd.DataFrame) -> None:
    """Render model evaluation metrics, feature importance, calibration, and design."""
    st.title("Model Report & Methodology")
    st.caption(
        "Transparent out-of-time evaluation comparing our models against a simple recency rule."
    )

    splits = metrics["splits"]
    st.markdown(
        f"**Test evaluation set:** {splits['test_rows']:,} customer snapshots across "
        f"{splits['test_snapshots']} future months, with an observed churn rate of "
        f"**{splits['test_churn_rate']:.1%}**."
    )

    comp_df = pd.DataFrame(metrics["test_comparison"]).rename(
        columns={
            "model": "Model",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "brier_score": "Brier Score",
            "precision_at_0_5": "Precision @ 0.5",
            "recall_at_0_5": "Recall @ 0.5",
            "precision_at_top_10_pct": "Precision @ Top 10%",
            "recall_at_top_20_pct": "Recall @ Top 20%",
            "lift_at_top_10_pct": "Lift @ Top 10%",
        }
    )
    st.subheader("Test Set Comparison (Before Production Refit)")
    st.dataframe(
        comp_df,
        width="stretch",
        hide_index=True,
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Brier Score": st.column_config.NumberColumn(format="%.4f"),
            "Precision @ 0.5": st.column_config.NumberColumn(format="%.3f"),
            "Recall @ 0.5": st.column_config.NumberColumn(format="%.3f"),
            "Precision @ Top 10%": st.column_config.NumberColumn(format="%.3f"),
            "Recall @ Top 20%": st.column_config.NumberColumn(format="%.3f"),
            "Lift @ Top 10%": st.column_config.NumberColumn(format="%.2fx"),
        },
    )

    col_imp, col_cal = st.columns(2)
    with col_imp:
        st.subheader("What Drives Predictions (Validation)")
        imp_sorted = importance_df.sort_values("importance_mean", ascending=True)
        fig = px.bar(
            imp_sorted,
            x="importance_mean",
            y="feature",
            orientation="h",
            labels={
                "importance_mean": "PR-AUC Drop When Shuffled (Permutation Importance)",
                "feature": "Feature",
            },
        )
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig, width="stretch")

    with col_cal:
        st.subheader("Probability Calibration (Validation)")
        cal_path = REPORTS_DIR / "calibration_plot.png"
        if cal_path.exists():
            st.image(str(cal_path), width="stretch")
        cal_info = metrics["calibration"]
        st.caption(
            f"Validation ECE before calibration: {cal_info['val_ece_before']:.4f} | "
            f"Isotonic calibration applied: {cal_info['calibration_applied']}."
        )

    st.subheader("How Churn Is Defined & Why the Split Is Leakage-Safe")
    st.markdown(
        """
- **Churn definition:** On any "pretend today" snapshot date *T*, a customer who bought at least once before *T* is labeled **churned (1)** if they place **zero purchases in the next 90 days `[T, T + 90 days)`**, and **retained (0)** otherwise.
- **No future leakage in features:** Every feature at snapshot *T* (recency, order counts, spend, return rate, trends) is computed strictly from transactions with `InvoiceDate < T`.
- **Purge gaps between splits:** Because each label looks 90 days ahead, we leave 90-day purge gaps between Train (`2010-06-10` to `2011-01-10`), Validation (`2011-04-10`, `2011-05-10`), and Test (`2011-08-10`, `2011-09-10`) so no training or validation label window overlaps a later split.
        """
    )


def render_upload_csv(model_bundle: dict) -> None:
    """Render Upload your CSV page: score any store transaction CSV in INR or GBP."""
    st.title("Score Your Own Store CSV")
    st.caption(
        "Upload a sales transaction CSV to clean orders, build leakage-safe customer signals, "
        "and generate a ranked win-back list using our trained model."
    )

    c_dl, c_cur = st.columns([1.2, 1.0])
    with c_dl:
        st.download_button(
            label="Download sample Indian store CSV (6 customers, in ₹)",
            data=build_sample_transactions_csv(),
            file_name="sample_indian_retail_transactions.csv",
            mime="text/csv",
        )
    with c_cur:
        up_currency_label = st.radio(
            "Prices in uploaded CSV are in:",
            options=["INR (₹)", "GBP (£)"],
            horizontal=True,
            key="upload_currency",
        )

    up_currency = "INR" if up_currency_label.startswith("INR") else "GBP"
    up_sym = "₹" if up_currency == "INR" else "£"

    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])
    if uploaded is None:
        st.info(
            "Required columns: **Invoice**, **StockCode**, **Quantity**, **InvoiceDate**, "
            "**Price**, **Customer ID** (optional: **Country**). "
            "Returns starting with `C` in Invoice are automatically separated."
        )
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read CSV file: {exc}")
        return

    if raw_df.empty:
        st.warning("The uploaded CSV has 0 rows.")
        return

    st.subheader("Map Your CSV Columns")
    cols = list(raw_df.columns)
    guessed = guess_column_mapping(cols)
    col_map: dict[str, str | None] = {}

    map_cols = st.columns(4)
    for idx, target in enumerate([*REQUIRED_UPLOAD_COLUMNS, "Country"]):
        with map_cols[idx % 4]:
            options = ["(Not provided)"] + cols if target == "Country" else cols
            default_col = guessed.get(target)
            default_idx = options.index(default_col) if default_col in options else 0
            choice = st.selectbox(target, options=options, index=default_idx, key=f"map_{target}")
            col_map[target] = None if choice == "(Not provided)" else choice

    try:
        scored_up, monthly_up, stats, snap_date = score_uploaded_dataframe(
            raw_df=raw_df,
            column_map=col_map,
            model_bundle=model_bundle,
            currency=up_currency,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    st.success(
        f"Cleaned {stats['raw_rows']:,} rows → {stats['clean_purchase_rows']:,} valid purchases "
        f"({stats['return_rows_separated']:,} returns separated). "
        f"Scored {len(scored_up):,} active customers as of **{snap_date.date()}**."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Customers Scored", f"{len(scored_up):,}")
    k2.metric("Predicted Churn Rate", f"{(scored_up['churn_probability'] >= 0.5).mean():.1%}")
    k3.metric("Total 90-Day Revenue at Risk", f"{up_sym}{scored_up['revenue_at_risk'].sum():,.0f}")

    out_cols = {
        "customer_id": "Customer ID",
        "country": "Country",
        "churn_probability": "Churn Probability",
        "risk_band": "Risk Band",
        "avg_90d_spend": f"Typical 90d Spend ({up_sym})",
        "revenue_at_risk": f"Revenue at Risk ({up_sym})",
        "recency_days": "Days Since Last Order",
        "frequency_365d": "Orders (Last 365d)",
    }
    view_up = scored_up[list(out_cols.keys())].rename(columns=out_cols)
    st.dataframe(
        view_up,
        width="stretch",
        hide_index=True,
        column_config={
            "Customer ID": st.column_config.NumberColumn(format="%d"),
            "Churn Probability": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="percent"
            ),
            f"Typical 90d Spend ({up_sym})": st.column_config.NumberColumn(format=f"{up_sym}%,.0f"),
            f"Revenue at Risk ({up_sym})": st.column_config.NumberColumn(format=f"{up_sym}%,.0f"),
            "Days Since Last Order": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    st.download_button(
        label="Download scored win-back list (CSV)",
        data=view_up.to_csv(index=False).encode("utf-8"),
        file_name="custom_winback_list.csv",
        mime="text/csv",
    )

    st.subheader("Inspect a Customer From Your Upload")
    benchmarks = compute_typical_benchmarks(scored_up)
    chosen_id = st.selectbox(
        "Choose Customer ID",
        options=scored_up["customer_id"].tolist(),
        key="upload_lookup_id",
    )
    cust_row = scored_up[scored_up["customer_id"] == chosen_id].iloc[0]
    st.caption(HEURISTIC_DISCLAIMER)
    for reason in generate_customer_reasons(
        cust_row,
        benchmarks=benchmarks,
        top_k=3,
        currency_symbol=up_sym,
        currency_scale=1.0,
    ):
        st.markdown(f"- {reason}")

    cust_m = monthly_up[monthly_up["customer_id"] == chosen_id].sort_values("month")
    if not cust_m.empty:
        fig = px.bar(
            cust_m,
            x="month",
            y="revenue",
            text="orders",
            labels={"month": "Month", "revenue": f"Monthly Spend ({up_sym})", "orders": "Orders"},
        )
        fig.update_traces(
            texttemplate="%{text} ord",
            textposition="outside",
            hovertemplate=f"<b>%{{x}}</b><br>Spend: {up_sym}%{{y:,.0f}}<br>Orders: %{{text}}<extra></extra>",
        )
        fig.update_layout(yaxis_tickprefix=up_sym, margin=dict(t=20, b=20))
        st.plotly_chart(fig, width="stretch")


def main() -> None:
    """Configure Streamlit page and route between the 6 dashboard pages."""
    st.set_page_config(
        page_title="Repeat-Buyer Churn Radar",
        page_icon="📡",
        layout="wide",
    )

    try:
        scored = load_scored_customers()
        monthly = load_customer_monthly()
        metrics = load_metrics()
        importance_df = load_feature_importance()
        model_bundle = load_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Go to",
            options=[
                "Overview",
                "Live predictor",
                "Upload your CSV",
                "Win-back list",
                "Customer lookup",
                "Model report",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        currency_label = st.radio(
            "Display Currency",
            options=["INR (₹)", "GBP (£)"],
            horizontal=True,
            help=f"Displays Indian Rupees (₹) using 1 GBP = ₹{INR_PER_GBP:.0f} on the UK benchmark.",
        )
        currency_code = "INR" if currency_label.startswith("INR") else "GBP"
        sym = "₹" if currency_code == "INR" else "£"
        scale = INR_PER_GBP if currency_code == "INR" else 1.0

        st.divider()
        st.caption(
            f"**Active Model:** {model_bundle.get('model_name', 'Unknown')}\n\n"
            f"**Demo Data As Of:** {model_bundle.get('scoring_snapshot', 'Unknown')}\n\n"
            f"**Demo Customers:** {len(scored):,}"
        )

    if page == "Overview":
        render_overview(scored, metrics, sym=sym, scale=scale)
    elif page == "Live predictor":
        render_live_predictor(
            scored,
            model_bundle,
            currency_code=currency_code,
            sym=sym,
            scale=scale,
        )
    elif page == "Upload your CSV":
        render_upload_csv(model_bundle)
    elif page == "Win-back list":
        render_winback_list(scored, sym=sym, scale=scale)
    elif page == "Customer lookup":
        render_customer_lookup(scored, monthly, sym=sym, scale=scale)
    elif page == "Model report":
        render_model_report(metrics, importance_df)


if __name__ == "__main__":
    main()
