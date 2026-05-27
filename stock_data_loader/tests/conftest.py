"""Shared pytest fixtures."""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture()
def sample_df() -> pl.DataFrame:
    """Minimal canonical OHLCV DataFrame."""
    return pl.DataFrame(
        {
            "date": [
                datetime.date(2024, 1, 2),
                datetime.date(2024, 1, 3),
                datetime.date(2024, 1, 4),
            ],
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "open": [185.0, 186.0, 184.0],
            "high": [187.0, 188.0, 186.0],
            "low": [184.0, 185.0, 182.0],
            "close": [186.5, 187.0, 183.0],
            "volume": [50_000_000, 55_000_000, 48_000_000],
        }
    )


@pytest.fixture()
def raw_csv_df() -> pl.DataFrame:
    """Simulates a CSV with string date column and mixed capitalization."""
    return pl.DataFrame(
        {
            "Date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "Open": ["185.0", "186.0", "184.0"],
            "High": ["187.0", "188.0", "186.0"],
            "Low": ["184.0", "185.0", "182.0"],
            "Close": ["186.5", "187.0", "183.0"],
            "Volume": ["50000000", "55000000", "48000000"],
        }
    )


@pytest.fixture()
def tmp_csv(tmp_path: Path, sample_df: pl.DataFrame) -> Path:
    path = tmp_path / "aapl.csv"
    sample_df.write_csv(path)
    return path


@pytest.fixture()
def tmp_parquet_dir(tmp_path: Path) -> Path:
    return tmp_path / "parquet_store"
