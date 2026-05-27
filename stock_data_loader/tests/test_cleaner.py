"""Tests for stock_data_loader.cleaner."""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from stock_data_loader.cleaner import clean


def test_clean_canonical_df_unchanged(sample_df: pl.DataFrame) -> None:
    result = clean(sample_df)
    assert len(result) == 3
    assert result["close"].dtype == pl.Float64


def test_clean_adds_symbol_column(sample_df: pl.DataFrame) -> None:
    df = sample_df.drop("symbol")
    result = clean(df, symbol="TSLA")
    assert "symbol" in result.columns
    assert result["symbol"][0] == "TSLA"


def test_clean_drops_null_close() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
            "symbol": ["X", "X"],
            "close": [None, 100.0],
        }
    )
    result = clean(df)
    assert len(result) == 1
    assert result["close"][0] == 100.0


def test_clean_drops_nonpositive_close() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
            "symbol": ["X", "X"],
            "close": [0.0, -5.0],
        }
    )
    result = clean(df)
    assert len(result) == 0


def test_clean_parses_string_date() -> None:
    df = pl.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "symbol": ["A", "A"],
            "close": [100.0, 101.0],
        }
    )
    result = clean(df)
    assert result["date"].dtype == pl.Date
    assert result["date"][0] == datetime.date(2024, 1, 2)


def test_clean_resolves_date_alias() -> None:
    df = pl.DataFrame(
        {
            "timestamp": ["2024-01-02"],
            "symbol": ["A"],
            "close": [100.0],
        }
    )
    result = clean(df)
    assert "date" in result.columns


def test_clean_resolves_symbol_alias() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 2)],
            "ticker": ["GOOG"],
            "close": [150.0],
        }
    )
    result = clean(df)
    assert "symbol" in result.columns
    assert result["symbol"][0] == "GOOG"


def test_clean_fixes_inverted_high_low() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 2)],
            "symbol": ["A"],
            "open": [100.0],
            "high": [95.0],  # inverted!
            "low": [105.0],
            "close": [100.0],
        }
    )
    result = clean(df)
    assert result["high"][0] >= result["low"][0]


def test_clean_deduplicates_rows() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 2), datetime.date(2024, 1, 2)],
            "symbol": ["A", "A"],
            "close": [100.0, 101.0],
        }
    )
    result = clean(df)
    assert len(result) == 1
    assert result["close"][0] == 101.0  # keep="last"


def test_clean_sorts_by_date() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 5), datetime.date(2024, 1, 2)],
            "symbol": ["A", "A"],
            "close": [105.0, 100.0],
        }
    )
    result = clean(df)
    assert result["date"][0] == datetime.date(2024, 1, 2)


def test_clean_raises_on_missing_close() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime.date(2024, 1, 2)],
            "symbol": ["A"],
            "open": [100.0],
        }
    )
    with pytest.raises(ValueError, match="close"):
        clean(df)


def test_clean_raises_on_missing_date() -> None:
    df = pl.DataFrame({"symbol": ["A"], "close": [100.0]})
    with pytest.raises(ValueError, match="date"):
        clean(df)


def test_clean_casts_numeric_strings() -> None:
    df = pl.DataFrame(
        {
            "date": ["2024-01-02"],
            "symbol": ["A"],
            "open": ["100"],
            "high": ["105"],
            "low": ["98"],
            "close": ["102"],
            "volume": ["1000000"],
        }
    )
    result = clean(df)
    assert result["close"].dtype == pl.Float64
    assert result["volume"].dtype == pl.Int64


def test_clean_datetime_column_becomes_date() -> None:
    import datetime as dt

    df = pl.DataFrame(
        {
            "date": [dt.datetime(2024, 1, 2, 9, 30, 0)],
            "symbol": ["A"],
            "close": [100.0],
        }
    )
    result = clean(df)
    assert result["date"].dtype == pl.Date
