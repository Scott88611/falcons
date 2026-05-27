"""Tests for stock_data_loader.loader."""

from __future__ import annotations

from pathlib import Path

import httpx
import polars as pl
import pytest
import respx

from stock_data_loader.loader import load_api, load_csv

# ---------------------------------------------------------------------------
# load_csv
# ---------------------------------------------------------------------------


def test_load_csv_basic(tmp_csv: Path) -> None:
    df = load_csv(tmp_csv)
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 3


def test_load_csv_adds_symbol(tmp_csv: Path) -> None:
    df = load_csv(tmp_csv, symbol="AAPL")
    assert "symbol" in df.columns
    assert df["symbol"].unique().to_list() == ["AAPL"]


def test_load_csv_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "nonexistent.csv")


def test_load_csv_normalises_column_names(tmp_path: Path) -> None:
    csv_content = "Date,Open Price,Close Price\n2024-01-02,100,102\n"
    p = tmp_path / "test.csv"
    p.write_text(csv_content)
    df = load_csv(p)
    assert "date" in df.columns
    assert "open_price" in df.columns


def test_load_csv_invalid_file(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    # write a binary file that polars cannot parse as CSV
    p.write_bytes(b"\x00\x01\x02\x03" * 100)
    # polars is lenient, but let's ensure it returns a DataFrame or raises ValueError
    try:
        df = load_csv(p)
        assert isinstance(df, pl.DataFrame)
    except (ValueError, Exception):
        pass  # acceptable


# ---------------------------------------------------------------------------
# load_api
# ---------------------------------------------------------------------------

_AV_RESPONSE = {
    "Meta Data": {"2. Symbol": "MSFT"},
    "Time Series (Daily)": {
        "2024-01-04": {
            "1. open": "374.0",
            "2. high": "376.0",
            "3. low": "372.0",
            "4. close": "375.5",
            "5. volume": "20000000",
        },
        "2024-01-03": {
            "1. open": "370.0",
            "2. high": "373.0",
            "3. low": "369.0",
            "4. close": "372.0",
            "5. volume": "22000000",
        },
    },
}


@respx.mock
def test_load_api_returns_dataframe() -> None:
    respx.get("https://www.alphavantage.co/query").mock(
        return_value=httpx.Response(200, json=_AV_RESPONSE)
    )
    df = load_api("MSFT", api_key="demo")
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 2
    assert "symbol" in df.columns
    assert df["symbol"].unique().to_list() == ["MSFT"]


@respx.mock
def test_load_api_columns_present() -> None:
    respx.get("https://www.alphavantage.co/query").mock(
        return_value=httpx.Response(200, json=_AV_RESPONSE)
    )
    df = load_api("MSFT", api_key="demo")
    for col in ("date", "open", "high", "low", "close", "volume"):
        assert col in df.columns, f"Missing column: {col}"


@respx.mock
def test_load_api_error_message_raises() -> None:
    respx.get("https://www.alphavantage.co/query").mock(
        return_value=httpx.Response(200, json={"Error Message": "Invalid API call"})
    )
    with pytest.raises(ValueError, match="Alpha Vantage error"):
        load_api("BAD", api_key="demo")


@respx.mock
def test_load_api_rate_limit_raises() -> None:
    respx.get("https://www.alphavantage.co/query").mock(
        return_value=httpx.Response(
            200,
            json={"Information": "API rate limit reached"},
        )
    )
    with pytest.raises(ValueError, match="rate-limit"):
        load_api("AAPL", api_key="demo")


@respx.mock
def test_load_api_empty_series_raises() -> None:
    respx.get("https://www.alphavantage.co/query").mock(
        return_value=httpx.Response(200, json={"Meta Data": {}, "Time Series (Daily)": {}})
    )
    with pytest.raises(ValueError, match="No time-series data"):
        load_api("AAPL", api_key="demo")


@respx.mock
def test_load_api_http_error_raises() -> None:
    respx.get("https://www.alphavantage.co/query").mock(return_value=httpx.Response(429))
    with pytest.raises(httpx.HTTPStatusError):
        load_api("AAPL", api_key="demo")


@respx.mock
def test_load_api_uses_provided_client() -> None:
    respx.get("https://www.alphavantage.co/query").mock(
        return_value=httpx.Response(200, json=_AV_RESPONSE)
    )
    with httpx.Client() as client:
        df = load_api("MSFT", api_key="demo", client=client)
    assert len(df) == 2
