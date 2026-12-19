"""End-to-end runner: download check, data cleaning, snapshot features, training, and scoring."""

from __future__ import annotations

import sys
from pathlib import Path

from src.data_prep import prepare_data
from src.train import run_training_pipeline


def main() -> int:
    """Run the complete Repeat-Buyer Churn Radar pipeline."""
    project_root = Path(__file__).resolve().parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"

    try:
        transactions, returns, cleaning_stats = prepare_data(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR during data preparation:\n{exc}", file=sys.stderr)
        return 1

    run_training_pipeline(
        transactions=transactions,
        returns=returns,
        processed_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        cleaning_stats=cleaning_stats,
    )
    print("\nPipeline finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
