# Repeat-Buyer Churn Radar

**Live App:** https://repeat-buyer-churn-radar.streamlit.app/

An end-to-end machine learning project and plain-language Streamlit dashboard that identifies which existing retail customers are unlikely to buy again in the next 90 days — and ranks them by **expected 90-day revenue at risk** so a small-business owner knows who to win back first.

## Problem Statement

Unlike subscription businesses, online retailers do not receive cancellation notices when a customer leaves. A buyer simply stops ordering. Without a systematic early-warning radar, retention campaigns waste budget on loyal regulars or reach out too late after high-value customers have already drifted away.

**Repeat-Buyer Churn Radar** solves this by:
1. Cleaning raw transaction logs and separating product returns from revenue.
2. Taking monthly "pretend today" snapshots (`T`) across historical data.
3. Predicting whether an active customer will make **zero purchases in the next 90 days** `[T, T + 90 days)`.
4. Ranking current customers by `expected revenue at risk = churn_probability × avg_90d_spend`.

## Why Churn Is Defined This Way

In non-contractual retail, churn must be defined over a fixed forward inactivity window. Using a **90-day no-purchase horizon** from a snapshot date `T`:
- Every customer who bought at least once before `T` gets a clear binary outcome (`1` = zero orders in `[T, T + 90 days)`, `0` = at least one repeat order).
- The business action is immediate: any customer with high churn probability and high typical 90-day spend goes to the top of the 90-day win-back outreach list.

## Data Source

- **Dataset:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (real UK-based online giftware retailer, `2009-12-01` to `2011-12-09`, `1,067,371` raw rows across two Excel sheets).
- **Cleaned dataset:** `776,596` valid purchase rows and `17,587` valid return rows (`C`-prefixed invoices) after removing `34,335` exact duplicates, `235,151` rows missing `Customer ID`, `70` non-positive quantity/price purchase rows, and `2,829` non-product fee/postage/adjustment rows (`POST`, `DOT`, `M`, `D`, `BANK CHARGES`, `CRUK`, `AMAZONFEE`, `ADJUST`, `S`, `B`, etc.).

## Approach

- **Monthly snapshots:** 16 snapshots on the 10th of each month (`2010-06-10` to `2011-09-10`).
- **Purged chronological split:**
  - **Train:** `2010-06-10` to `2011-01-10` (8 snapshots, `28,588` rows, `55.1%` churn rate)
  - **Purge gap:** `2011-02-10` and `2011-03-10` excluded so train labels ending `2011-04-10` do not overlap validation
  - **Validation:** `2011-04-10` and `2011-05-10` (2 snapshots, `9,556` rows, `65.1%` churn rate)
  - **Purge gap:** `2011-06-10` and `2011-07-10` excluded so validation labels ending `2011-08-08` do not overlap test
  - **Test:** `2011-08-10` and `2011-09-10` (2 snapshots, `10,407` rows, `58.69%` churn rate)
- **Features (15 leakage-safe signals):** recency, order frequencies (`30d`, `90d`, `180d`, `365d`), monetary spend (`90d`, `365d`), average order value, left-censored tenure, average days between orders, recency vs. usual buying gap, 90-day order trend, return rate, unique products purchased, and `is_uk`.
- **Models compared:**
  1. **Baseline:** `recency_days` risk score (`recency_days / (recency_days + 90)`, where `0.5` equals the 90-day inactivity rule)
  2. **Logistic Regression** (`SimpleImputer` + `log1p` on money/count features + `StandardScaler`)
  3. **HistGradientBoostingClassifier** (native missing-value handling)
- **Calibration & Scoring:** Validation calibration was checked (`ECE = 0.0437`, `max bin error = 0.0590`; below the miscalibration trigger, so raw LR probabilities were kept). Selected model `LR (C=0.1)` was refitted on all 16 labeled snapshots (`67,528` rows) to score `4,261` customers active in the past 365 days as of `2011-12-10`, identifying `£671,140` in raw expected 90-day revenue at risk (`£614,768` when 43 wholesale outlier accounts are capped at the 99th-percentile spend of `£4,786`).

## Results (Test Set, Before Final Refit)

Test set size: `10,407` customer-snapshots | Observed test churn rate: `58.69%`

| Model | ROC-AUC | PR-AUC | Brier Score | Precision @ 0.5 | Recall @ 0.5 | Precision @ Top 10% | Recall @ Top 20% | Lift @ Top 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (Recency Rule) | 0.7647 | 0.8120 | 0.1964 | 0.739 | 0.790 | 0.917 | 0.300 | 1.56x |
| **Logistic Regression (`LR (C=0.1)`)** | **0.8057** | **0.8303** | **0.1786** | 0.713 | 0.916 | **0.917** | **0.304** | **1.56x** |
| HistGradientBoosting (`depth=4, lr=0.05`) | 0.7998 | 0.8296 | 0.1801 | 0.705 | 0.926 | 0.915 | 0.302 | 1.56x |

## Design Decisions (Leakage Precautions)

- **Strict temporal cutoff (`InvoiceDate < T`):** Every feature and return rate at snapshot `T` uses only transactions strictly before `T`, and customers with zero prior purchases before `T` are excluded.
- **Half-open label window `[T, T + 90 days)`:** A purchase exactly at `T` counts toward retention (`churn = 0`), never toward historical features.
- **Purge gaps between splits:** Dropping 2 snapshots between Train/Validation and Validation/Test ensures zero overlap between any split's 90-day outcome window and the next split's snapshot dates.
- **Separation of evaluation and production refit:** Hyperparameter search, calibration inspection, and permutation importance run strictly on Validation; test metrics are computed strictly before refitting `LR (C=0.1)` on all 16 snapshots for `2011-12-10` scoring.
- **Wholesale outlier guard:** `43` high-spend wholesale accounts exceed the 99th percentile (`£4,786` / `₹502,574` 90-day spend); the dashboard preserves exact raw totals while offering a 1-click 99th-percentile cap toggle on **Overview** and **Win-back list**.
- **Indian Rupee (`₹`) localization & currency-safe inference:** The dashboard defaults to **INR (`₹`)** (with a sidebar toggle back to `GBP (£)`), ships an Indian sample CSV (`India`, `UAE`, `Singapore` in `₹`), and scales `INR` inputs to GBP-equivalent (`₹105/£`) inside the trained `LR (C=0.1)` pipeline so Indian store numbers are scored on the exact distribution the model was trained on.
- **Interactive CSV scoring (`Upload your CSV`):** Users can upload their own transaction CSV, map columns interactively, or download the Indian sample CSV template to score active customers live.

## How to Run

```bash
python -m venv .venv
pip install -r requirements.txt
python run_pipeline.py
streamlit run app/app.py
```

*(On Windows PowerShell, activate `.venv\Scripts\Activate.ps1` or run `.\.venv\Scripts\python.exe` directly. Run `pytest` to execute all 11 unit and Streamlit integration tests.)*

## Streamlit Community Cloud Deployment

The Streamlit app runs purely from `data/processed/`, `models/`, and `reports/` with **no raw data required**:
1. Push this repository (including `data/processed/*.parquet`, `models/churn_model.joblib`, `reports/*`, `app/app.py`, `src/`, and `requirements.txt`, while `data/raw/` remains gitignored).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to your repository and set the main file path to `app/app.py`.
3. Deploy — Streamlit installs `requirements.txt` and serves all 6 pages (**Overview**, **Live predictor**, **Upload your CSV**, **Win-back list**, **Customer lookup**, and **Model report**) directly from the cached artifacts.

**Deployed Demo:** https://repeat-buyer-churn-radar.streamlit.app/

## Screenshots

### 1. Overview
![Overview](docs/screenshots/01_overview.png)

### 2. Live Customer Churn Predictor
![Live Predictor](docs/screenshots/02_live_predictor.png)

### 3. Score Your Own Store CSV
![Upload Your CSV](docs/screenshots/03_upload_csv.png)

### 4. Win-Back Priority List
![Win-Back List](docs/screenshots/04_winback_list.jpg)

### 5. Customer Lookup
![Customer Lookup](docs/screenshots/05_customer_lookup.png)

### 6. Model Report & Methodology
![Model Report Metrics](docs/screenshots/06_model_report_metrics.png)
![Model Report Methodology](docs/screenshots/07_model_report_methodology.png)

## Honest Limitations

- **Single retailer with wholesale buyers:** The dataset comes from one UK online giftware business with many wholesale/bulk accounts (producing skewed spend distributions).
- **Truncated customer tenure:** Transaction history begins on `2009-12-01`, so `tenure_days` is left-censored for customers acquired earlier.
- **Seasonal shift in test set:** The two test snapshots (`2011-08-10` and `2011-09-10`) evaluate 90-day outcomes spanning the Q4 Christmas shopping peak.
- **Only two test snapshots:** Out-of-time evaluation covers two monthly cohorts rather than a full multi-year cycle.
- **Heuristic explanations are not causal:** Customer lookup reasons are rule-based comparisons against typical customer medians to aid business intuition, not causal interventions.
