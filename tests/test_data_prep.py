"""Unit tests for Online Retail II cleaning rules."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_prep import clean_transactions


def test_cleaning_rules_order_and_counts() -> None:
    """Verify deduplication, missing ID removal, returns separation, and fee filtering."""
    raw = pd.DataFrame(
        [
            # Valid purchase (duplicated twice -> 1 removed)
            {
                "Invoice": "500001",
                "StockCode": "85123A",
                "Description": "LANTERN",
                "Quantity": 2,
                "InvoiceDate": "2011-01-05 10:00:00",
                "Price": 10.0,
                "Customer ID": 12345.0,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "500001",
                "StockCode": "85123A",
                "Description": "LANTERN",
                "Quantity": 2,
                "InvoiceDate": "2011-01-05 10:00:00",
                "Price": 10.0,
                "Customer ID": 12345.0,
                "Country": "United Kingdom",
            },
            # Missing Customer ID -> removed
            {
                "Invoice": "500002",
                "StockCode": "85123A",
                "Description": "LANTERN",
                "Quantity": 1,
                "InvoiceDate": "2011-01-05 11:00:00",
                "Price": 10.0,
                "Customer ID": None,
                "Country": "United Kingdom",
            },
            # Return invoice starting with 'C' -> kept in returns frame
            {
                "Invoice": "C500003",
                "StockCode": "85123A",
                "Description": "LANTERN",
                "Quantity": -1,
                "InvoiceDate": "2011-01-06 12:00:00",
                "Price": 10.0,
                "Customer ID": 12345.0,
                "Country": "United Kingdom",
            },
            # Non-positive price -> removed from purchases
            {
                "Invoice": "500004",
                "StockCode": "85123A",
                "Description": "FREE",
                "Quantity": 1,
                "InvoiceDate": "2011-01-06 13:00:00",
                "Price": 0.0,
                "Customer ID": 12345.0,
                "Country": "United Kingdom",
            },
            # Non-product StockCode -> removed
            {
                "Invoice": "500005",
                "StockCode": "POST",
                "Description": "POSTAGE",
                "Quantity": 1,
                "InvoiceDate": "2011-01-07 09:00:00",
                "Price": 15.0,
                "Customer ID": 12345.0,
                "Country": "United Kingdom",
            },
        ]
    )

    purchases, returns, stats = clean_transactions(raw)

    assert stats["raw_rows"] == 6
    assert stats["duplicates_removed"] == 1
    assert stats["missing_customer_id_removed"] == 1
    assert stats["return_rows_separated"] == 1
    assert stats["non_positive_qty_or_price_removed"] == 1
    assert stats["non_product_stockcode_removed"] == 1
    assert stats["clean_purchase_rows"] == 1
    assert stats["clean_return_rows"] == 1

    assert len(purchases) == 1
    assert purchases.iloc[0]["customer_id"] == 12345
    assert purchases.iloc[0]["revenue"] == pytest.approx(20.0)
    assert len(returns) == 1
    assert returns.iloc[0]["invoice"] == "C500003"
