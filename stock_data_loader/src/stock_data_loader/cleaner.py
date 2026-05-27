"""Data-cleaning pipeline for raw OHLCV DataFrames."""

from __future__ import annotations

import polars as pl

# Column aliases we try to resolve to canonical names
_DATE_ALIASES = ("date", "timestamp", "time", "datetime", "trade_date")
_SYMBOL_ALIASES = ("symbol", "ticker", "stock", "code")


def _resolve_column(df: pl.DataFrame, candidates: tuple[str, ...], canonical: str) -> pl.DataFrame:
    """Rename the first matching alias to *canonical*, or leave unchanged."""
    for alias in candidates:
        if alias in df.columns and alias != canonical:
            return df.rename({alias: canonical})
    return df


def clean(df: pl.DataFrame, *, symbol: str | None = None) -> pl.DataFrame:
    """Normalise a raw OHLCV DataFrame to the canonical schema.

    Steps applied in order:
    1. Resolve column aliases → canonical names.
    2. Cast all OHLCV columns to their target dtypes.
    3. Parse ``date`` to :class:`polars.Date` if it is still a string.
    4. Drop rows where ``close`` is null or non-positive.
    5. Ensure ``high >= low`` (swap if inverted).
    6. Sort by ``symbol``, ``date`` ascending.
    7. Drop duplicate ``(symbol, date)`` rows (keep last).

    Args:
        df: Raw DataFrame from :func:`load_csv` or :func:`load_api`.
        symbol: Override / fill-in the ``symbol`` column when absent.

    Returns:
        Cleaned :class:`polars.DataFrame` conforming to :data:`OHLCV_SCHEMA`.

    Raises:
        ValueError: When mandatory columns are missing after alias resolution.
    """
    df = _resolve_column(df, _DATE_ALIASES, "date")
    df = _resolve_column(df, _SYMBOL_ALIASES, "symbol")

    if symbol is not None and "symbol" not in df.columns:
        df = df.with_columns(pl.lit(symbol).alias("symbol"))

    _require_columns(df, ["date", "close"])

    # Cast numeric OHLCV columns
    numeric_cols = ["open", "high", "low", "close"]
    for col in numeric_cols:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Float64))

    if "volume" in df.columns:
        df = df.with_columns(pl.col(col).cast(pl.Int64) for col in ["volume"])

    # Parse date string → Date
    if df["date"].dtype == pl.String:
        df = _parse_date_string(df)
    elif df["date"].dtype == pl.Datetime:
        df = df.with_columns(pl.col("date").dt.date().alias("date"))

    # Drop null / non-positive close
    df = df.filter(pl.col("close").is_not_null() & (pl.col("close") > 0))

    # Fix inverted high/low
    if "high" in df.columns and "low" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("high") < pl.col("low"))
            .then(pl.col("low"))
            .otherwise(pl.col("high"))
            .alias("high"),
            pl.when(pl.col("high") < pl.col("low"))
            .then(pl.col("high"))
            .otherwise(pl.col("low"))
            .alias("low"),
        )

    # Sort
    sort_keys = [k for k in ["symbol", "date"] if k in df.columns]
    if sort_keys:
        df = df.sort(sort_keys)

    # Dedup
    dedup_keys = [k for k in ["symbol", "date"] if k in df.columns]
    if dedup_keys:
        df = df.unique(subset=dedup_keys, keep="last", maintain_order=True)

    return df


def _require_columns(df: pl.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after alias resolution: {missing}")


_DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d-%m-%Y", "%Y%m%d"]


def _parse_date_string(df: pl.DataFrame) -> pl.DataFrame:
    for fmt in _DATE_FORMATS:
        try:
            return df.with_columns(pl.col("date").str.to_date(fmt, strict=False).alias("date"))
        except Exception:
            continue
    # Last resort: let Polars infer
    return df.with_columns(pl.col("date").str.to_date(strict=False).alias("date"))
