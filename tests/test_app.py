"""End-to-end Streamlit AppTest checks across all 5 dashboard pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HAS_ARTIFACTS = (
    (PROJECT_ROOT / "data" / "processed" / "scored_customers.parquet").exists()
    and (PROJECT_ROOT / "models" / "churn_model.joblib").exists()
)


@pytest.mark.skipif(not HAS_ARTIFACTS, reason="Requires generated pipeline artifacts.")
def test_all_six_streamlit_pages_render_without_error() -> None:
    """Verify Overview, Live predictor, Upload CSV, Win-back list, Customer lookup, Model report."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Overview defaults to INR (₹)
    assert any("₹" in m.value for m in at.metric)

    # Toggle wholesale outlier cap on Overview and switch currency to GBP (£)
    at.checkbox[0].set_value(True).run()
    assert not at.exception
    at.sidebar.radio[1].set_value("GBP (£)").run()
    assert not at.exception
    assert any("£" in m.value for m in at.metric)
    at.sidebar.radio[1].set_value("INR (₹)").run()
    assert not at.exception

    # Live predictor + preset switch
    at.sidebar.radio[0].set_value("Live predictor").run()
    assert not at.exception
    at.radio[0].set_value("Loyal Regular (Low Risk)").run()
    assert not at.exception

    # Upload your CSV (initial prompt & sample download button)
    at.sidebar.radio[0].set_value("Upload your CSV").run()
    assert not at.exception
    assert len(at.title) == 1

    # Win-back list + country filter + outlier cap toggle
    at.sidebar.radio[0].set_value("Win-back list").run()
    assert not at.exception
    at.checkbox[0].set_value(True).run()
    at.selectbox[0].set_value("United Kingdom").run()
    assert not at.exception

    # Customer lookup (valid & invalid ID)
    at.sidebar.radio[0].set_value("Customer lookup").run()
    assert not at.exception
    at.number_input[0].set_value(999999).run()
    assert not at.exception
    assert len(at.warning) == 1

    # Model report
    at.sidebar.radio[0].set_value("Model report").run()
    assert not at.exception
