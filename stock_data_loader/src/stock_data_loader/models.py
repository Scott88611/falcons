"""Shared types and schema definitions."""

from typing import Final

import polars as pl

PolarsDataType = type[pl.DataType] | pl.DataType

# Canonical column names after cleaning
OHLCV_SCHEMA: Final[dict[str, PolarsDataType]] = {
    "date": pl.Date,
    "symbol": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Int64,
}

# Alpha Vantage TIME_SERIES_DAILY key mapping → canonical name
AV_COLUMN_MAP: Final[dict[str, str]] = {
    "1. open": "open",
    "2. high": "high",
    "3. low": "low",
    "4. close": "close",
    "5. volume": "volume",
}
