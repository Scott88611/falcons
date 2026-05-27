"""Bronze layer: raw ingest partitioned by source / date / symbol.

Path convention:  {lake_root}/bronze/{source}/dt={date}/{symbol}.parquet

No transformation is applied here — data is stored exactly as received from
the upstream source so that every downstream step is fully reproducible.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path

import polars as pl


def ingest_bronze(
    symbols: list[str],
    date: datetime.date,
    *,
    lake_root: str | Path,
    source: str = "yfinance",
    overwrite: bool = False,
    _fetcher: Callable[[str, datetime.date], pl.DataFrame] | None = None,
) -> list[Path]:
    """Fetch raw OHLCV data and write to Bronze layer without transformation.

    Args:
        symbols: Ticker symbols to ingest.
        date: Trading date to fetch.
        lake_root: Root directory of the data lake.
        source: Data-source identifier used as path component (e.g. ``"yfinance"``).
        overwrite: Replace existing file when ``True``; skip when ``False``.
        _fetcher: Injected fetcher for testing; defaults to the yfinance fetcher.

    Returns:
        Paths of files that were actually written (skipped files are excluded).

    Raises:
        ImportError: When *source* is ``"yfinance"`` but yfinance is not installed.
        ValueError: When *source* is not recognised.
    """
    lake_root = Path(lake_root)
    fetcher = _fetcher if _fetcher is not None else _make_fetcher(source)
    written: list[Path] = []

    for symbol in symbols:
        path = bronze_path(lake_root, source, date, symbol)
        if path.exists() and not overwrite:
            continue
        raw = fetcher(symbol, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.write_parquet(path, compression="snappy")
        written.append(path)

    return written


def read_bronze(
    date: datetime.date,
    *,
    lake_root: str | Path,
    source: str = "yfinance",
    symbols: list[str] | None = None,
) -> pl.DataFrame:
    """Read all Bronze Parquet files for *date* into a single DataFrame.

    Args:
        date: Trading date whose files to read.
        lake_root: Root directory of the data lake.
        source: Data-source identifier used in the Bronze path.
        symbols: When provided, only these symbols are loaded.

    Returns:
        Concatenated raw DataFrame.

    Raises:
        FileNotFoundError: When the date directory or matching files do not exist.
    """
    lake_root = Path(lake_root)
    date_dir = lake_root / "bronze" / source / f"dt={date}"
    if not date_dir.exists():
        raise FileNotFoundError(f"No Bronze data for {source}/{date}: {date_dir}")

    files = sorted(date_dir.glob("*.parquet"))
    if symbols is not None:
        files = [f for f in files if f.stem in symbols]
    if not files:
        raise FileNotFoundError(f"No Bronze Parquet files under {date_dir}")

    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")


def bronze_path(lake_root: Path, source: str, date: datetime.date, symbol: str) -> Path:
    """Return the canonical Bronze Parquet path for a symbol / date."""
    return lake_root / "bronze" / source / f"dt={date}" / f"{symbol}.parquet"


# ---------------------------------------------------------------------------
# Source fetchers
# ---------------------------------------------------------------------------


def _make_fetcher(source: str) -> Callable[[str, datetime.date], pl.DataFrame]:
    if source == "yfinance":
        return _fetch_yfinance
    raise ValueError(f"Unknown source: {source!r}. Supported sources: 'yfinance'")


def _fetch_yfinance(symbol: str, date: datetime.date) -> pl.DataFrame:
    """Download one trading day of OHLCV data from Yahoo Finance via yfinance."""
    try:
        import yfinance as yf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for Bronze ingestion. Install it with: uv add yfinance"
        ) from exc

    ticker = yf.Ticker(symbol)
    end = date + datetime.timedelta(days=1)
    hist = ticker.history(start=str(date), end=str(end), auto_adjust=True)

    if hist.empty:
        return pl.DataFrame(
            schema={
                "date": pl.Date,
                "symbol": pl.String,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Int64,
            }
        )

    df = pl.from_pandas(hist.reset_index())
    df = df.rename({c: c.lower().replace(" ", "_") for c in df.columns})
    drop_cols = [c for c in df.columns if c in ("dividends", "stock_splits", "capital_gains")]
    if drop_cols:
        df = df.drop(drop_cols)
    return df.with_columns(pl.lit(symbol).alias("symbol"))
