"""Train, validate, calibrate, evaluate, and score the churn prediction models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features import (
    ALL_MONTHLY_SNAPSHOTS,
    FEATURE_COLUMNS,
    MONEY_AND_COUNT_FEATURES,
    OTHER_NUMERIC_FEATURES,
    SCORING_SNAPSHOT,
    build_labeled_snapshots,
    build_snapshot_features,
)

RANDOM_SEED = 42


@dataclass(frozen=True)
class ModelCandidate:
    """Candidate model specification for validation search."""

    name: str
    family: str
    params: dict[str, Any]


def build_lr_pipeline(c_value: float) -> Pipeline:
    """Create Logistic Regression pipeline with median imputation, log1p, and scaling."""
    money_count_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    other_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("money_count", money_count_pipe, MONEY_AND_COUNT_FEATURES),
            ("other", other_pipe, OTHER_NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(alpha=1.0 / c_value, max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def build_hgb_pipeline(params: dict[str, Any]) -> Pipeline:
    """Create HistGradientBoostingClassifier pipeline (handles NaNs natively)."""
    return Pipeline(
        [
            (
                "model",
                HistGradientBoostingClassifier(
                    random_state=RANDOM_SEED,
                    **params,
                ),
            )
        ]
    )


def build_pipeline_from_candidate(candidate: ModelCandidate) -> Pipeline:
    """Instantiate a scikit-learn Pipeline from a ModelCandidate config."""
    if candidate.family == "logistic_regression":
        return build_lr_pipeline(float(candidate.params["C"]))
    if candidate.family == "hist_gradient_boosting":
        return build_hgb_pipeline(candidate.params)
    raise ValueError(f"Unknown model family: {candidate.family}")


def get_search_candidates() -> list[ModelCandidate]:
    """Return 6 candidate configs across Logistic Regression (2) and HistGradientBoosting (4)."""
    return [
        ModelCandidate("LR (C=0.1)", "logistic_regression", {"C": 0.1}),
        ModelCandidate("LR (C=1.0)", "logistic_regression", {"C": 1.0}),
        ModelCandidate(
            "HGB (depth=4, lr=0.05)",
            "hist_gradient_boosting",
            {
                "max_depth": 4,
                "learning_rate": 0.05,
                "max_iter": 200,
                "min_samples_leaf": 50,
                "l2_regularization": 1.0,
            },
        ),
        ModelCandidate(
            "HGB (depth=6, lr=0.05)",
            "hist_gradient_boosting",
            {
                "max_depth": 6,
                "learning_rate": 0.05,
                "max_iter": 200,
                "min_samples_leaf": 50,
                "l2_regularization": 1.0,
            },
        ),
        ModelCandidate(
            "HGB (depth=5, lr=0.08)",
            "hist_gradient_boosting",
            {
                "max_depth": 5,
                "learning_rate": 0.08,
                "max_iter": 250,
                "min_samples_leaf": 100,
                "l2_regularization": 5.0,
            },
        ),
        ModelCandidate(
            "HGB (depth=3, lr=0.10)",
            "hist_gradient_boosting",
            {
                "max_depth": 3,
                "learning_rate": 0.10,
                "max_iter": 200,
                "min_samples_leaf": 30,
                "l2_regularization": 0.1,
            },
        ),
    ]


def baseline_recency_probabilities(recency_days: np.ndarray | pd.Series) -> np.ndarray:
    """Monotonic recency_days score mapped to [0, 1) where 90 days = 0.5."""
    rec = np.asarray(recency_days, dtype=float)
    return np.clip(rec / (rec + 90.0), 0.0, 1.0 - 1e-9)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute ranking, calibration, and business-targeting metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    base_rate = float(y_true.mean())

    order = np.argsort(-y_prob, kind="mergesort")
    k10 = max(1, int(round(0.10 * n)))
    k20 = max(1, int(round(0.20 * n)))

    prec_top10 = float(y_true[order[:k10]].mean())
    rec_top20 = float(y_true[order[:k20]].sum() / max(1, y_true.sum()))
    lift_top10 = float(prec_top10 / base_rate) if base_rate > 0 else 0.0

    y_pred_05 = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "precision_at_0_5": float(precision_score(y_true, y_pred_05, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, y_pred_05, zero_division=0)),
        "precision_at_top_10_pct": prec_top10,
        "recall_at_top_20_pct": rec_top20,
        "lift_at_top_10_pct": lift_top10,
    }


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Return (expected_calibration_error, max_bin_error) across probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    max_err = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        err = abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
        ece += (mask.sum() / n) * err
        max_err = max(max_err, err)
    return float(ece), float(max_err)


def fit_calibration_and_plot(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    model_name: str,
    plot_path: Path,
) -> tuple[IsotonicRegression | None, dict[str, Any]]:
    """Check validation calibration, fit IsotonicRegression if miscalibrated, and save plot."""
    ece_raw, max_err_raw = _compute_ece(y_val, val_probs, n_bins=10)
    brier_raw = float(brier_score_loss(y_val, val_probs))

    needs_calibration = ece_raw > 0.05 or max_err_raw > 0.08
    calibrator: IsotonicRegression | None = None
    val_probs_cal = val_probs

    if needs_calibration:
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        val_probs_cal = calibrator.fit_transform(val_probs, y_val)

    prob_true_raw, prob_pred_raw = calibration_curve(y_val, val_probs, n_bins=10, strategy="uniform")

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.plot(prob_pred_raw, prob_true_raw, marker="o", label=f"{model_name} (uncalibrated)")

    cal_info: dict[str, Any] = {
        "calibration_applied": bool(needs_calibration),
        "val_ece_before": ece_raw,
        "val_max_bin_error_before": max_err_raw,
        "val_brier_before": brier_raw,
        "curve_raw": {
            "prob_pred": [float(x) for x in prob_pred_raw],
            "prob_true": [float(x) for x in prob_true_raw],
        },
    }

    if calibrator is not None:
        prob_true_cal, prob_pred_cal = calibration_curve(
            y_val, val_probs_cal, n_bins=10, strategy="uniform"
        )
        ax.plot(prob_pred_cal, prob_true_cal, marker="s", label="After Isotonic calibration")
        ece_after, max_err_after = _compute_ece(y_val, val_probs_cal, n_bins=10)
        cal_info["val_ece_after"] = ece_after
        cal_info["val_max_bin_error_after"] = max_err_after
        cal_info["val_brier_after"] = float(brier_score_loss(y_val, val_probs_cal))
        cal_info["curve_calibrated"] = {
            "prob_pred": [float(x) for x in prob_pred_cal],
            "prob_true": [float(x) for x in prob_true_cal],
        }

    ax.set_title("Validation Calibration Curve")
    ax.set_xlabel("Mean Predicted Churn Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return calibrator, cal_info


def assign_risk_band(prob: pd.Series) -> pd.Series:
    """Assign plain-language churn risk bands from calibrated probability."""
    return pd.cut(
        prob,
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low", "Medium", "High"],
    ).astype(str)


def build_customer_monthly(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly order count and revenue per customer for app timelines."""
    df = transactions[["customer_id", "invoice", "invoice_date", "revenue"]].copy()
    df["month"] = df["invoice_date"].dt.to_period("M").astype(str)
    monthly = (
        df.groupby(["customer_id", "month"], as_index=False)
        .agg(
            orders=("invoice", "nunique"),
            revenue=("revenue", "sum"),
        )
        .sort_values(["customer_id", "month"])
        .reset_index(drop=True)
    )
    return monthly


def score_snapshot_customers(
    transactions: pd.DataFrame,
    returns: pd.DataFrame | None,
    snapshot_date: pd.Timestamp | str,
    model_bundle: dict[str, Any],
    outlier_quantile: float = 0.99,
) -> pd.DataFrame:
    """Build features at snapshot_date, score active 365d buyers, and flag wholesale outliers."""
    feats = build_snapshot_features(transactions, returns, snapshot_date)
    active = feats[feats["frequency_365d"] >= 1].copy().reset_index(drop=True)

    extra_cols = [
        "churn_probability",
        "revenue_at_risk",
        "capped_avg_90d_spend",
        "capped_revenue_at_risk",
        "is_wholesale_outlier",
        "risk_band",
    ]
    if active.empty:
        for col in extra_cols:
            active[col] = pd.Series(dtype=object if col == "risk_band" else float)
        return active

    model = model_bundle["model"]
    calibrator = model_bundle.get("calibrator")
    feature_cols = model_bundle.get("feature_columns", FEATURE_COLUMNS)

    raw_probs = model.predict_proba(active[feature_cols])[:, 1]
    if calibrator is not None:
        probs = np.clip(calibrator.predict(raw_probs), 0.0, 1.0)
    else:
        probs = raw_probs

    active["churn_probability"] = probs
    active["revenue_at_risk"] = active["churn_probability"] * active["avg_90d_spend"]

    if len(active) >= 20:
        spend_cap = float(active["avg_90d_spend"].quantile(outlier_quantile))
        active["is_wholesale_outlier"] = active["avg_90d_spend"] > spend_cap
        active["capped_avg_90d_spend"] = np.minimum(active["avg_90d_spend"], spend_cap)
    else:
        active["is_wholesale_outlier"] = False
        active["capped_avg_90d_spend"] = active["avg_90d_spend"]

    active["capped_revenue_at_risk"] = (
        active["churn_probability"] * active["capped_avg_90d_spend"]
    )
    active["risk_band"] = assign_risk_band(active["churn_probability"])
    return active.sort_values("revenue_at_risk", ascending=False).reset_index(drop=True)


def run_training_pipeline(
    transactions: pd.DataFrame,
    returns: pd.DataFrame,
    processed_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    cleaning_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Execute temporal snapshot building, search, test evaluation, refit, and scoring."""
    np.random.seed(RANDOM_SEED)
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Building Temporal Snapshots ===")
    snapshots = build_labeled_snapshots(transactions, returns, ALL_MONTHLY_SNAPSHOTS)

    train_df = snapshots[snapshots["split"] == "train"].copy()
    val_df = snapshots[snapshots["split"] == "val"].copy()
    test_df = snapshots[snapshots["split"] == "test"].copy()
    purged_df = snapshots[snapshots["split"] == "purged"].copy()

    print(
        f"Snapshot rows -> Train: {len(train_df):,} ({train_df['snapshot_date'].nunique()} snapshots), "
        f"Purged gaps: {len(purged_df):,} ({purged_df['snapshot_date'].nunique()} snapshots), "
        f"Val: {len(val_df):,} ({val_df['snapshot_date'].nunique()} snapshots), "
        f"Test: {len(test_df):,} ({test_df['snapshot_date'].nunique()} snapshots)"
    )

    x_train, y_train = train_df[FEATURE_COLUMNS], train_df["churn"].to_numpy()
    x_val, y_val = val_df[FEATURE_COLUMNS], val_df["churn"].to_numpy()
    x_test, y_test = test_df[FEATURE_COLUMNS], test_df["churn"].to_numpy()

    # Baseline on validation & test
    val_base_probs = baseline_recency_probabilities(val_df["recency_days"])
    val_base_metrics = compute_metrics(y_val, val_base_probs)

    # Small time-aware hyperparameter search on validation set (6 configs total across LR & HGB)
    candidates = get_search_candidates()
    search_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for cand in candidates:
        pipe = build_pipeline_from_candidate(cand)
        pipe.fit(x_train, y_train)
        val_probs = pipe.predict_proba(x_val)[:, 1]
        metrics = compute_metrics(y_val, val_probs)
        fitted_models[cand.name] = pipe
        search_rows.append(
            {
                "name": cand.name,
                "family": cand.family,
                "params": cand.params,
                "val_pr_auc": metrics["pr_auc"],
                "val_roc_auc": metrics["roc_auc"],
                "val_brier": metrics["brier_score"],
            }
        )

    search_df = pd.DataFrame(search_rows).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    best_lr_row = search_df[search_df["family"] == "logistic_regression"].iloc[0]
    best_hgb_row = search_df[search_df["family"] == "hist_gradient_boosting"].iloc[0]
    winner_row = search_df.iloc[0]

    best_lr_name = str(best_lr_row["name"])
    best_hgb_name = str(best_hgb_row["name"])
    winner_name = str(winner_row["name"])
    winner_cand = next(c for c in candidates if c.name == winner_name)
    winner_model = fitted_models[winner_name]

    print("\n=== Validation Search Results (sorted by PR-AUC) ===")
    print(search_df[["name", "val_pr_auc", "val_roc_auc", "val_brier"]].to_string(index=False))
    print(f"Baseline recency validation PR-AUC: {val_base_metrics['pr_auc']:.4f}")
    print(f"Selected model: {winner_name}")

    # Calibration check on validation for the winning model
    winner_val_probs = winner_model.predict_proba(x_val)[:, 1]
    cal_plot_path = reports_dir / "calibration_plot.png"
    calibrator, cal_info = fit_calibration_and_plot(
        y_val=y_val,
        val_probs=winner_val_probs,
        model_name=winner_name,
        plot_path=cal_plot_path,
    )
    print(
        f"Validation calibration -> ECE before: {cal_info['val_ece_before']:.4f}, "
        f"Max bin error: {cal_info['val_max_bin_error_before']:.4f}, "
        f"Isotonic applied: {cal_info['calibration_applied']}"
    )

    # Permutation importance on validation set
    perm = permutation_importance(
        winner_model,
        x_val,
        y_val,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    importance_path = reports_dir / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    # Final Test Evaluation (strictly BEFORE refitting on all labeled snapshots)
    test_base_probs = baseline_recency_probabilities(test_df["recency_days"])
    test_lr_probs = fitted_models[best_lr_name].predict_proba(x_test)[:, 1]
    test_hgb_probs = fitted_models[best_hgb_name].predict_proba(x_test)[:, 1]

    comparison_rows = [
        {"model": "Baseline (Recency Rule)", **compute_metrics(y_test, test_base_probs)},
        {"model": f"Logistic Regression ({best_lr_name})", **compute_metrics(y_test, test_lr_probs)},
        {"model": f"HistGradientBoosting ({best_hgb_name})", **compute_metrics(y_test, test_hgb_probs)},
    ]

    if calibrator is not None:
        winner_test_raw = winner_model.predict_proba(x_test)[:, 1]
        winner_test_cal = calibrator.predict(winner_test_raw)
        comparison_rows.append(
            {
                "model": f"Selected + Isotonic ({winner_name})",
                **compute_metrics(y_test, winner_test_cal),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    print("\n=== Final Test Set Comparison (BEFORE Refit) ===")
    print(f"Test set size: {len(test_df):,} customer-snapshots | Test churn rate: {y_test.mean():.2%}")
    print(comparison_df.to_string(index=False))

    # Refit chosen model with chosen hyperparameters on ALL 16 labeled snapshots
    print(f"\nRefitting {winner_name} on all {len(snapshots):,} labeled snapshot rows...")
    refit_model = build_pipeline_from_candidate(winner_cand)
    refit_model.fit(snapshots[FEATURE_COLUMNS], snapshots["churn"].to_numpy())

    model_bundle = {
        "model": refit_model,
        "calibrator": calibrator,
        "model_name": winner_name,
        "family": winner_cand.family,
        "params": winner_cand.params,
        "feature_columns": FEATURE_COLUMNS,
        "scoring_snapshot": str(SCORING_SNAPSHOT.date()),
    }
    model_path = models_dir / "churn_model.joblib"
    joblib.dump(model_bundle, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Saved model bundle to {model_path} ({model_size_mb:.2f} MB)")
    if model_size_mb >= 50.0:
        raise RuntimeError(f"Saved model exceeded 50 MB limit: {model_size_mb:.2f} MB")

    # Score "today" (T_now = 2011-12-10) for customers active in the last 365 days
    active_365 = score_snapshot_customers(
        transactions=transactions,
        returns=returns,
        snapshot_date=SCORING_SNAPSHOT,
        model_bundle=model_bundle,
    )

    scored_path = processed_dir / "scored_customers.parquet"
    active_365.to_parquet(scored_path, index=False)
    print(f"Saved {len(active_365):,} scored customers to {scored_path}")

    # Monthly customer timelines for Streamlit Customer Lookup
    customer_monthly = build_customer_monthly(transactions)
    monthly_path = processed_dir / "customer_monthly.parquet"
    customer_monthly.to_parquet(monthly_path, index=False)
    print(f"Saved {len(customer_monthly):,} customer-month rows to {monthly_path}")

    selected_test_row = comparison_df.iloc[-1] if calibrator is not None else comparison_df.loc[
        comparison_df["model"].str.contains(winner_name, regex=False)
    ].iloc[0]

    report_payload: dict[str, Any] = {
        "random_seed": RANDOM_SEED,
        "cleaning_stats": cleaning_stats or {},
        "splits": {
            "train_rows": int(len(train_df)),
            "train_snapshots": int(train_df["snapshot_date"].nunique()),
            "train_churn_rate": float(y_train.mean()),
            "purged_rows": int(len(purged_df)),
            "purged_snapshots": int(purged_df["snapshot_date"].nunique()),
            "val_rows": int(len(val_df)),
            "val_snapshots": int(val_df["snapshot_date"].nunique()),
            "val_churn_rate": float(y_val.mean()),
            "test_rows": int(len(test_df)),
            "test_snapshots": int(test_df["snapshot_date"].nunique()),
            "test_churn_rate": float(y_test.mean()),
            "all_labeled_rows": int(len(snapshots)),
            "all_labeled_snapshots": int(snapshots["snapshot_date"].nunique()),
        },
        "validation_search": search_rows,
        "baseline_val": val_base_metrics,
        "selected_model": {
            "name": winner_name,
            "family": winner_cand.family,
            "params": winner_cand.params,
            "model_size_mb": round(model_size_mb, 3),
        },
        "calibration": cal_info,
        "test_comparison": comparison_df.to_dict(orient="records"),
        "selected_test_metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in selected_test_row.to_dict().items()
        },
        "scoring_summary": {
            "scoring_snapshot": str(SCORING_SNAPSHOT.date()),
            "customers_scored": int(len(active_365)),
            "mean_predicted_churn_prob": float(active_365["churn_probability"].mean()),
            "predicted_churners_ge_50pct": int((active_365["churn_probability"] >= 0.5).sum()),
            "predicted_churn_rate_ge_50pct": float((active_365["churn_probability"] >= 0.5).mean()),
            "total_avg_90d_spend": float(active_365["avg_90d_spend"].sum()),
            "total_revenue_at_risk": float(active_365["revenue_at_risk"].sum()),
            "total_capped_revenue_at_risk": float(active_365["capped_revenue_at_risk"].sum()),
            "wholesale_outliers_flagged": int(active_365["is_wholesale_outlier"].sum()),
            "wholesale_spend_cap_99pct": float(active_365["capped_avg_90d_spend"].max()),
        },
    }

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics report to {metrics_path}")
    return report_payload
