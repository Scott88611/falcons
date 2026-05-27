"""Tests for stock_data_loader.storage."""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pytest

from stock_data_loader.storage import query_parquet, save_parquet

# ---------------------------------------------------------------------------
# save_parquet
# ---------------------------------------------------------------------------


def test_save_parquet_creates_file(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    paths = save_parquet(sample_df, tmp_parquet_dir)
    assert len(paths) == 1
    assert paths[0].exists()


def test_save_parquet_with_partition(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    paths = save_parquet(sample_df, tmp_parquet_dir, partition_by=["symbol"])
    assert len(paths) == 1
    assert "symbol=AAPL" in str(paths[0])


def test_save_parquet_multiple_symbols(tmp_parquet_dir: Path) -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 2)] * 2,
            "symbol": ["AAPL", "MSFT"],
            "close": [186.5, 375.0],
        }
    )
    paths = save_parquet(df, tmp_parquet_dir, partition_by=["symbol"])
    assert len(paths) == 2
    symbols = {p.parent.name for p in paths}
    assert "symbol=AAPL" in symbols
    assert "symbol=MSFT" in symbols


def test_save_parquet_overwrite(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    save_parquet(sample_df, tmp_parquet_dir)
    new_df = sample_df.with_columns(pl.col("close") * 2)
    save_parquet(new_df, tmp_parquet_dir, overwrite=True)
    result = query_parquet(tmp_parquet_dir)
    # should have overwritten data
    assert result["close"].max() > sample_df["close"].max()  # type: ignore[operator]


def test_save_parquet_merge_no_overwrite(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    save_parquet(sample_df, tmp_parquet_dir)
    extra = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 5)],
            "symbol": ["AAPL"],
            "open": [190.0],
            "high": [192.0],
            "low": [189.0],
            "close": [191.0],
            "volume": [60_000_000],
        }
    )
    save_parquet(extra, tmp_parquet_dir, overwrite=False)
    result = query_parquet(tmp_parquet_dir)
    assert len(result) == 4


def test_save_parquet_invalid_partition_col(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        save_parquet(sample_df, tmp_parquet_dir, partition_by=["nonexistent"])


# ---------------------------------------------------------------------------
# query_parquet
# ---------------------------------------------------------------------------


def test_query_parquet_returns_dataframe(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    save_parquet(sample_df, tmp_parquet_dir)
    result = query_parquet(tmp_parquet_dir)
    assert isinstance(result, pl.DataFrame)
    assert len(result) == 3


def test_query_parquet_custom_sql(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    save_parquet(sample_df, tmp_parquet_dir)
    result = query_parquet(
        tmp_parquet_dir,
        sql="SELECT symbol, close FROM stock_data WHERE close > 185",
    )
    assert "symbol" in result.columns
    assert all(result["close"] > 185)


def test_query_parquet_with_filters(sample_df: pl.DataFrame, tmp_parquet_dir: Path) -> None:
    save_parquet(sample_df, tmp_parquet_dir, partition_by=["symbol"])
    result = query_parquet(tmp_parquet_dir, filters={"symbol": "AAPL"})
    assert len(result) == 3


def test_query_parquet_no_files_raises(tmp_parquet_dir: Path) -> None:
    tmp_parquet_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError):
        query_parquet(tmp_parquet_dir)


def test_query_parquet_partitioned_roundtrip(tmp_parquet_dir: Path) -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 2), datetime.date(2024, 1, 3)],
            "symbol": ["GOOG", "GOOG"],
            "close": [140.0, 141.0],
        }
    )
    save_parquet(df, tmp_parquet_dir, partition_by=["symbol"])
    result = query_parquet(tmp_parquet_dir)
    assert len(result) == 2
    assert result["symbol"].unique().to_list() == ["GOOG"]
