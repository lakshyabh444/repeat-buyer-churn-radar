"""Download, cache, and clean the UCI Online Retail II dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import requests

DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_FILENAME = "online_retail_ii.zip"
EXCEL_FILENAME = "online_retail_II.xlsx"
RAW_PARQUET_FILENAME = "online_retail_II_raw.parquet"

NON_PRODUCT_STOCK_CODES: frozenset[str] = frozenset(
    {
        "POST",
        "D",
        "M",
        "DOT",
        "BANK CHARGES",
        "CRUK",
        "AMAZONFEE",
        "ADJUST",
        "ADJUST2",
        "S",
        "B",
        "C2",
        "C3",
        "TEST001",
        "TEST002",
    }
)


def ensure_dataset_available(raw_dir: Path) -> Path:
    """Ensure the raw Excel or cached raw parquet exists in `raw_dir`.

    Downloads and extracts the UCI Online Retail II archive if missing.
    Raises RuntimeError with explicit manual instructions if download fails.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_parquet = raw_dir / RAW_PARQUET_FILENAME
    excel_path = raw_dir / EXCEL_FILENAME
    zip_path = raw_dir / ZIP_FILENAME

    if raw_parquet.exists() or excel_path.exists():
        return excel_path

    if not zip_path.exists():
        print(f"Downloading UCI Online Retail II dataset from {DATASET_URL} ...")
        try:
            with requests.get(DATASET_URL, stream=True, timeout=(20, 60)) as resp:
                resp.raise_for_status()
                with zip_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            handle.write(chunk)
        except Exception as exc:  # noqa: BLE001
            if zip_path.exists():
                zip_path.unlink()
            raise RuntimeError(
                "Dataset download failed.\n"
                f"Please download manually from: {DATASET_URL}\n"
                f"Save the zip file as: {zip_path.resolve()}\n"
                f"(or extract '{EXCEL_FILENAME}' into: {raw_dir.resolve()})\n"
                f"Original error: {exc}"
            ) from exc

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Failed to extract '{zip_path}'. Please extract '{EXCEL_FILENAME}' "
            f"manually into '{raw_dir.resolve()}'. Error: {exc}"
        ) from exc

    if not excel_path.exists():
        raise FileNotFoundError(
            f"Expected '{EXCEL_FILENAME}' inside '{raw_dir.resolve()}' after unzipping."
        )
    return excel_path


def load_raw_dataframe(raw_dir: Path) -> pd.DataFrame:
    """Load both sheets of online_retail_II.xlsx as a single DataFrame, cached as parquet."""
    ensure_dataset_available(raw_dir)
    raw_parquet = raw_dir / RAW_PARQUET_FILENAME
    excel_path = raw_dir / EXCEL_FILENAME

    if raw_parquet.exists():
        print(f"Loading cached raw parquet: {raw_parquet}")
        return pd.read_parquet(raw_parquet)

    print(f"Reading both sheets from {excel_path} (this takes ~1 minute once)...")
    sheets = pd.read_excel(
        excel_path,
        sheet_name=None,
        dtype={"Invoice": str, "StockCode": str},
    )
    df = pd.concat(sheets.values(), ignore_index=True)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    if "Description" in df.columns:
        df["Description"] = df["Description"].astype("string")
    df["Country"] = df["Country"].astype("string")

    df.to_parquet(raw_parquet, index=False)
    print(f"Cached raw workbook to {raw_parquet} ({len(df):,} rows)")
    return df


def clean_transactions(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Clean Online Retail II rows and separate purchase transactions from returns.

    Returns (transactions_clean, returns_clean, cleaning_stats).
    """
    stats: dict[str, int] = {"raw_rows": len(raw_df)}
    df = raw_df.copy()

    # 1. Drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    stats["duplicates_removed"] = before - len(df)

    # 2. Drop missing Customer ID, then cast to int
    before = len(df)
    df = df.dropna(subset=["Customer ID"]).copy()
    stats["missing_customer_id_removed"] = before - len(df)
    df["Customer ID"] = df["Customer ID"].astype("int64")

    # Normalize string keys and parse datetime
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["InvoiceDate"])
    stats["invalid_date_removed"] = before - len(df)

    # 3. Separate returns (Invoices starting with 'C')
    is_return = df["Invoice"].str.upper().str.startswith("C")
    returns = df[is_return].copy()
    purchases = df[~is_return].copy()
    stats["return_rows_separated"] = len(returns)

    # 4. Drop Price <= 0 or Quantity <= 0 from purchases (after separating returns)
    before = len(purchases)
    purchases = purchases[(purchases["Price"] > 0) & (purchases["Quantity"] > 0)].copy()
    stats["non_positive_qty_or_price_removed"] = before - len(purchases)

    # 5. Drop non-product StockCodes
    before = len(purchases)
    non_product_mask = purchases["StockCode"].str.upper().isin(NON_PRODUCT_STOCK_CODES)
    purchases = purchases[~non_product_mask].copy()
    stats["non_product_stockcode_removed"] = before - len(purchases)

    before_ret = len(returns)
    ret_non_product = returns["StockCode"].str.upper().isin(NON_PRODUCT_STOCK_CODES)
    returns = returns[~ret_non_product & (returns["Price"] > 0)].copy()
    stats["return_non_product_or_nonpos_price_removed"] = before_ret - len(returns)

    # 6. Compute revenue and standardize column names
    rename_map = {
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": "customer_id",
        "Country": "country",
    }
    purchases = purchases.rename(columns=rename_map)
    returns = returns.rename(columns=rename_map)

    purchases["revenue"] = purchases["quantity"].astype(float) * purchases["price"].astype(float)
    returns["revenue"] = returns["quantity"].astype(float) * returns["price"].astype(float)

    keep_cols = [
        "invoice",
        "stock_code",
        "quantity",
        "price",
        "revenue",
        "invoice_date",
        "customer_id",
        "country",
    ]
    purchases = purchases[keep_cols].reset_index(drop=True)
    returns = returns[keep_cols].reset_index(drop=True)

    stats["clean_purchase_rows"] = len(purchases)
    stats["clean_return_rows"] = len(returns)
    return purchases, returns, stats


def print_cleaning_summary(stats: dict[str, int]) -> None:
    """Print a human-readable summary of rows removed at each cleaning step."""
    print("\n=== Data Cleaning Summary ===")
    print(f"Raw rows loaded:                        {stats['raw_rows']:>10,}")
    print(f"Exact duplicate rows removed:           {stats['duplicates_removed']:>10,}")
    print(f"Missing Customer ID removed:            {stats['missing_customer_id_removed']:>10,}")
    print(f"Invalid InvoiceDate removed:            {stats['invalid_date_removed']:>10,}")
    print(f"Return rows ('C' invoices) separated:   {stats['return_rows_separated']:>10,}")
    print(f"Price <= 0 or Quantity <= 0 removed:    {stats['non_positive_qty_or_price_removed']:>10,}")
    print(f"Non-product StockCodes removed:         {stats['non_product_stockcode_removed']:>10,}")
    print(f"Clean purchase rows retained:           {stats['clean_purchase_rows']:>10,}")
    print(f"Clean return rows retained:             {stats['clean_return_rows']:>10,}")


def prepare_data(raw_dir: Path, processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Run full data load, clean, and save cleaned parquet artifacts."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_dataframe(raw_dir)
    purchases, returns, stats = clean_transactions(raw_df)
    print_cleaning_summary(stats)

    tx_path = processed_dir / "transactions_clean.parquet"
    ret_path = processed_dir / "returns_clean.parquet"
    purchases.to_parquet(tx_path, index=False)
    returns.to_parquet(ret_path, index=False)
    print(f"Saved cleaned transactions to {tx_path}")
    print(f"Saved cleaned returns to      {ret_path}")
    return purchases, returns, stats
