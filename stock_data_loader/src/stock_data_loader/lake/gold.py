"""Gold layer: research-ready feature wide table.

Path convention:  {lake_root}/gold/features.parquet

Reads from the Silver layer and computes a suite of technical features per
symbol.  The output is a single denormalised Parquet file that is ready for
model training or exploratory analysis.

Features computed
-----------------
- ``return_1d``, ``return_5d``, ``return_20d``  — close price returns
- ``ma_5``, ``ma_20``, ``ma_60``               — simple moving averages
- ``vol_20d``                                  — 20-day annualised volatility
- ``rsi_14``                                   — RSI with period 14
- ``macd``, ``macd_signal``                    — MACD(12, 26) and signal(9)
"""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl

from stock_data_loader.lake.silver import read_silver

_GOLD_FILENAME = "features.parquet"


def build_gold(
    *,
    lake_root: str | Path,
    lookback_days: int = 252,
    overwrite: bool = False,
    reference_date: datetime.date | None = None,
) -> Path:
    """Read Silver data, compute features, and write the Gold wide table.

    Args:
        lake_root: Root directory of the data lake.
        lookback_days: Calendar days of history to include (extra buffer is
            added automatically so rolling windows warm up correctly).
        overwrite: Replace the existing Gold file when ``True``; otherwise
            new rows are merged with deduplication on ``(symbol, date)``.
        reference_date: Cutoff date for Silver reads (defaults to today).

    Returns:
        Path of the Gold Parquet file written.

    Raises:
        FileNotFoundError: When no Silver data exists under *lake_root*.
    """
    lake_root = Path(lake_root)
    ref = reference_date or datetime.date.today()
    start = ref - datetime.timedelta(days=lookback_days + 120)

    silver = read_silver(lake_root=lake_root, start=start, end=ref)
    features = _compute_features(silver)

    gold_path = lake_root / "gold" / _GOLD_FILENAME
    gold_path.parent.mkdir(parents=True, exist_ok=True)

    if gold_path.exists() and not overwrite:
        existing = pl.read_parquet(gold_path)
        features = pl.concat([existing, features], how="diagonal_relaxed")
        keys = [c for c in ["symbol", "date"] if c in features.columns]
        if keys:
            features = features.unique(subset=keys, keep="last", maintain_order=True)
            features = features.sort(keys)

    features.write_parquet(gold_path, compression="snappy")
    return gold_path


def read_gold(*, lake_root: str | Path) -> pl.DataFrame:
    """Read the Gold feature table.

    Raises:
        FileNotFoundError: When the Gold file does not exist.
    """
    lake_root = Path(lake_root)
    gold_path = lake_root / "gold" / _GOLD_FILENAME
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold layer not found: {gold_path}")
    return pl.read_parquet(gold_path)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def _compute_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["symbol", "date"])

    # Returns: (close[t] / close[t-n]) - 1
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("return_1d"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("return_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("return_20d"),
    )

    # Simple moving averages
    df = df.with_columns(
        pl.col("close").rolling_mean(window_size=5, min_samples=1).over("symbol").alias("ma_5"),
        pl.col("close").rolling_mean(window_size=20, min_samples=1).over("symbol").alias("ma_20"),
        pl.col("close").rolling_mean(window_size=60, min_samples=1).over("symbol").alias("ma_60"),
    )

    # 20-day annualised volatility: σ_daily × √252
    df = df.with_columns(
        (
            pl.col("return_1d").rolling_std(window_size=20, min_samples=2).over("symbol")
            * (252.0**0.5)
        ).alias("vol_20d"),
    )

    # RSI and MACD require per-symbol EWM / rolling on raw Series
    df = _add_rsi(df, period=14)
    df = _add_macd(df, fast=12, slow=26, signal=9)

    return df


def _add_rsi(df: pl.DataFrame, *, period: int = 14) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for sym_df in df.partition_by("symbol", maintain_order=True):
        delta = sym_df["close"].diff()
        gain = delta.clip(lower_bound=0.0)
        loss = (-delta).clip(lower_bound=0.0)
        avg_gain = gain.rolling_mean(window_size=period, min_samples=period)
        avg_loss = loss.rolling_mean(window_size=period, min_samples=period)
        rs = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
        parts.append(sym_df.with_columns(rsi.alias("rsi_14")))
    if not parts:
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias("rsi_14"))
    return pl.concat(parts, how="diagonal_relaxed")


def _add_macd(df: pl.DataFrame, *, fast: int = 12, slow: int = 26, signal: int = 9) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for sym_df in df.partition_by("symbol", maintain_order=True):
        ema_fast = sym_df["close"].ewm_mean(span=fast, adjust=False)
        ema_slow = sym_df["close"].ewm_mean(span=slow, adjust=False)
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm_mean(span=signal, adjust=False)
        parts.append(
            sym_df.with_columns(
                macd_line.alias("macd"),
                signal_line.alias("macd_signal"),
            )
        )
    if not parts:
        return df.with_columns(
            pl.lit(None).cast(pl.Float64).alias("macd"),
            pl.lit(None).cast(pl.Float64).alias("macd_signal"),
        )
    return pl.concat(parts, how="diagonal_relaxed")
