"""Data loaders: CSV files and Alpha Vantage REST API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import polars as pl

from stock_data_loader.models import AV_COLUMN_MAP

# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

_CSV_DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d-%m-%Y"]


def load_csv(path: str | Path, *, symbol: str | None = None) -> pl.DataFrame:
    """Load OHLCV data from a CSV file.

    The CSV must contain at minimum a date column and a close column.
    ``symbol`` is added as a literal column when provided.

    Args:
        path: Path to the CSV file.
        symbol: Optional ticker symbol to tag rows with.

    Returns:
        Raw :class:`polars.DataFrame` (no cleaning applied).

    Raises:
        FileNotFoundError: When *path* does not exist.
        ValueError: When the file cannot be parsed as tabular data.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    try:
        df = pl.read_csv(path, try_parse_dates=True, infer_schema_length=500)
    except Exception as exc:
        raise ValueError(f"Cannot parse CSV at {path}: {exc}") from exc

    # Normalise column names to lowercase / strip whitespace
    df = df.rename({c: c.strip().lower().replace(" ", "_") for c in df.columns})

    if symbol is not None:
        df = df.with_columns(pl.lit(symbol).alias("symbol"))

    return df


# ---------------------------------------------------------------------------
# Alpha Vantage API loader
# ---------------------------------------------------------------------------

_AV_BASE = "https://www.alphavantage.co/query"


def load_api(
    symbol: str,
    api_key: str,
    *,
    outputsize: str = "compact",
    client: httpx.Client | None = None,
) -> pl.DataFrame:
    """Fetch daily OHLCV data from Alpha Vantage TIME_SERIES_DAILY.

    Args:
        symbol: Ticker symbol, e.g. ``"AAPL"``.
        api_key: Alpha Vantage API key.
        outputsize: ``"compact"`` (last 100 rows) or ``"full"`` (20+ years).
        client: Optional :class:`httpx.Client` for dependency injection / testing.

    Returns:
        Raw :class:`polars.DataFrame` with columns
        ``date, open, high, low, close, volume, symbol``.

    Raises:
        httpx.HTTPStatusError: On non-2xx responses.
        ValueError: When the API returns an error payload.
    """
    params: dict[str, str] = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": outputsize,
        "apikey": api_key,
    }

    own_client = client is None
    _client: httpx.Client = httpx.Client() if own_client else client  # type: ignore[assignment]
    try:
        response = _client.get(_AV_BASE, params=params, timeout=30)
        response.raise_for_status()
    finally:
        if own_client:
            _client.close()

    payload: dict[str, Any] = response.json()

    if "Error Message" in payload:
        raise ValueError(f"Alpha Vantage error: {payload['Error Message']}")
    if "Information" in payload:
        raise ValueError(f"Alpha Vantage rate-limit: {payload['Information']}")

    time_series: dict[str, dict[str, str]] = payload.get("Time Series (Daily)", {})
    if not time_series:
        raise ValueError(f"No time-series data returned for symbol '{symbol}'")

    rows = [
        {"date": date_str, **{AV_COLUMN_MAP[k]: v for k, v in ohlcv.items()}}
        for date_str, ohlcv in time_series.items()
    ]

    df = pl.DataFrame(rows).with_columns(pl.lit(symbol).alias("symbol"))
    return df
