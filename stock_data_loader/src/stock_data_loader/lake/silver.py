"""Silver layer: cleaned, schema-unified OHLCV data partitioned by symbol.

Path convention:  {lake_root}/silver/symbol={symbol}/data.parquet

Applies the full cleaning pipeline (alias resolution, type casts, dedup,
sort) and writes Hive-partitioned Parquet files. New records are merged
into existing Silver data unless *overwrite* is set.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl

from stock_data_loader.cleaner import clean
from stock_data_loader.lake.bronze import read_bronze
from stock_data_loader.storage import query_parquet, save_parquet


def promote_silver(
    date: datetime.date,
    *,
    lake_root: str | Path,
    source: str = "yfinance",
    overwrite: bool = False,
    symbols: list[str] | None = None,
) -> list[Path]:
    """Read Bronze files for *date*, clean them, and write to Silver layer.

    Args:
        date: Trading date whose Bronze files to process.
        lake_root: Root directory of the data lake.
        source: Data-source identifier used in the Bronze path.
        overwrite: Replace existing Silver data when ``True``; otherwise merge.
        symbols: When provided, only these symbols are processed.

    Returns:
        Paths of Silver files written.

    Raises:
        FileNotFoundError: When no Bronze files exist for *date*.
    """
    lake_root = Path(lake_root)
    raw = read_bronze(date, lake_root=lake_root, source=source, symbols=symbols)
    cleaned = clean(raw)
    silver_dir = lake_root / "silver"
    return save_parquet(cleaned, silver_dir, partition_by=["symbol"], overwrite=overwrite)


def read_silver(
    *,
    lake_root: str | Path,
    symbols: list[str] | None = None,
    start: datetime.date | None = None,
    end: datetime.date | None = None,
) -> pl.DataFrame:
    """Read Silver data with optional symbol and date-range filters.

    Args:
        lake_root: Root directory of the data lake.
        symbols: When provided, only these symbols are returned.
        start: Inclusive start date filter.
        end: Inclusive end date filter.

    Returns:
        Filtered Silver DataFrame.

    Raises:
        FileNotFoundError: When no Silver Parquet files exist under *lake_root*.
    """
    lake_root = Path(lake_root)
    silver_dir = lake_root / "silver"

    conditions: list[str] = []
    if symbols is not None:
        quoted = ", ".join(f"'{s}'" for s in symbols)
        conditions.append(f"symbol IN ({quoted})")
    if start is not None:
        conditions.append(f"date >= DATE '{start}'")
    if end is not None:
        conditions.append(f"date <= DATE '{end}'")

    if conditions:
        sql = "SELECT * FROM stock_data WHERE " + " AND ".join(conditions)
        return query_parquet(silver_dir, sql=sql)

    return query_parquet(silver_dir)
