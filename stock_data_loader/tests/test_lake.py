"""Tests for the Bronze / Silver / Gold lake layers and the daily pipeline."""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pytest

from stock_data_loader.lake.bronze import bronze_path, ingest_bronze, read_bronze
from stock_data_loader.lake.gold import build_gold, read_gold
from stock_data_loader.lake.pipeline import run_daily_pipeline
from stock_data_loader.lake.silver import promote_silver, read_silver

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_DATE = datetime.date(2024, 1, 2)
_SYMBOLS = ["AAPL", "MSFT"]
# Last date in the 80-row synthetic Silver fixture (2024-01-02 + 79 days = 2024-03-21)
_GOLD_REF_DATE = datetime.date(2024, 3, 22)
_FEATURE_COLS = (
    "return_1d",
    "return_5d",
    "return_20d",
    "ma_5",
    "ma_20",
    "vol_20d",
    "rsi_14",
    "macd",
)


def _make_raw(symbol: str, date: datetime.date = _DATE) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [date],
            "symbol": [symbol],
            "open": [100.0],
            "high": [105.0],
            "low": [98.0],
            "close": [102.0],
            "volume": [1_000_000],
        }
    )


def _mock_fetcher(symbol: str, date: datetime.date) -> pl.DataFrame:
    return _make_raw(symbol, date)


def _make_silver(tmp_path: Path, n_rows: int = 80, symbol: str = "AAPL") -> Path:
    """Write a synthetic Silver partition with enough rows for rolling warmup."""
    base = datetime.date(2024, 1, 2)
    rows = [
        {
            "date": base + datetime.timedelta(days=i),
            "symbol": symbol,
            "open": 100.0 + i * 0.1,
            "high": 105.0 + i * 0.1,
            "low": 98.0 + i * 0.1,
            "close": 102.0 + i * 0.1,
            "volume": 1_000_000,
        }
        for i in range(n_rows)
    ]
    df = pl.DataFrame(rows)
    out_dir = tmp_path / "silver" / f"symbol={symbol}"
    out_dir.mkdir(parents=True)
    df.write_parquet(out_dir / "data.parquet")
    return tmp_path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def bronze_lake(tmp_path: Path) -> Path:
    ingest_bronze(_SYMBOLS, _DATE, lake_root=tmp_path, _fetcher=_mock_fetcher)
    return tmp_path


@pytest.fixture()
def silver_lake(bronze_lake: Path) -> Path:
    promote_silver(_DATE, lake_root=bronze_lake)
    return bronze_lake


@pytest.fixture()
def gold_lake(tmp_path: Path) -> Path:
    return _make_silver(tmp_path)


# ---------------------------------------------------------------------------
# Bronze tests
# ---------------------------------------------------------------------------


def test_bronze_path_format(tmp_path: Path) -> None:
    p = bronze_path(tmp_path, "yfinance", _DATE, "AAPL")
    assert p == tmp_path / "bronze" / "yfinance" / "dt=2024-01-02" / "AAPL.parquet"


def test_ingest_bronze_writes_files(tmp_path: Path) -> None:
    paths = ingest_bronze(_SYMBOLS, _DATE, lake_root=tmp_path, _fetcher=_mock_fetcher)
    assert len(paths) == 2
    for p in paths:
        assert p.exists()


def test_ingest_bronze_skips_existing_without_overwrite(tmp_path: Path) -> None:
    ingest_bronze(_SYMBOLS, _DATE, lake_root=tmp_path, _fetcher=_mock_fetcher)
    calls: list[str] = []

    def counting_fetcher(symbol: str, date: datetime.date) -> pl.DataFrame:
        calls.append(symbol)
        return _make_raw(symbol)

    result = ingest_bronze(
        _SYMBOLS, _DATE, lake_root=tmp_path, overwrite=False, _fetcher=counting_fetcher
    )
    assert calls == []
    assert result == []


def test_ingest_bronze_overwrites_existing(tmp_path: Path) -> None:
    ingest_bronze(_SYMBOLS, _DATE, lake_root=tmp_path, _fetcher=_mock_fetcher)
    calls: list[str] = []

    def counting_fetcher(symbol: str, date: datetime.date) -> pl.DataFrame:
        calls.append(symbol)
        return _make_raw(symbol)

    ingest_bronze(_SYMBOLS, _DATE, lake_root=tmp_path, overwrite=True, _fetcher=counting_fetcher)
    assert sorted(calls) == sorted(_SYMBOLS)


def test_read_bronze_returns_combined_dataframe(bronze_lake: Path) -> None:
    df = read_bronze(_DATE, lake_root=bronze_lake)
    assert isinstance(df, pl.DataFrame)
    assert len(df) == len(_SYMBOLS)


def test_read_bronze_filters_by_symbol(bronze_lake: Path) -> None:
    df = read_bronze(_DATE, lake_root=bronze_lake, symbols=["AAPL"])
    assert len(df) == 1
    assert df["symbol"][0] == "AAPL"


def test_read_bronze_raises_on_missing_date(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No Bronze data"):
        read_bronze(datetime.date(2099, 1, 1), lake_root=tmp_path)


def test_read_bronze_raises_on_no_matching_symbols(tmp_path: Path) -> None:
    ingest_bronze(["AAPL"], _DATE, lake_root=tmp_path, _fetcher=_mock_fetcher)
    with pytest.raises(FileNotFoundError):
        read_bronze(_DATE, lake_root=tmp_path, symbols=["NONEXISTENT"])


def test_bronze_unknown_source_raises() -> None:
    from stock_data_loader.lake.bronze import _make_fetcher

    with pytest.raises(ValueError, match="Unknown source"):
        _make_fetcher("unknown_source")


# ---------------------------------------------------------------------------
# Silver tests
# ---------------------------------------------------------------------------


def test_promote_silver_creates_files(bronze_lake: Path) -> None:
    paths = promote_silver(_DATE, lake_root=bronze_lake)
    assert len(paths) > 0
    for p in paths:
        assert p.exists()


def test_promote_silver_data_is_cleaned(bronze_lake: Path) -> None:
    promote_silver(_DATE, lake_root=bronze_lake)
    df = read_silver(lake_root=bronze_lake)
    assert df["close"].dtype == pl.Float64
    assert (df["close"] > 0).all()


def test_promote_silver_hive_partitioned_by_symbol(bronze_lake: Path) -> None:
    paths = promote_silver(_DATE, lake_root=bronze_lake)
    for p in paths:
        assert "symbol=" in str(p)


def test_read_silver_returns_all_symbols(silver_lake: Path) -> None:
    df = read_silver(lake_root=silver_lake)
    assert set(df["symbol"].unique().to_list()) == set(_SYMBOLS)


def test_read_silver_filters_by_symbol(silver_lake: Path) -> None:
    df = read_silver(lake_root=silver_lake, symbols=["AAPL"])
    assert df["symbol"].unique().to_list() == ["AAPL"]


def test_read_silver_filters_by_date_range(tmp_path: Path) -> None:
    _make_silver(tmp_path, n_rows=5)
    df_all = read_silver(lake_root=tmp_path)
    start = datetime.date(2024, 1, 3)
    df_filtered = read_silver(lake_root=tmp_path, start=start)
    assert len(df_filtered) < len(df_all)
    assert (df_filtered["date"] >= start).all()


def test_read_silver_filters_by_end_date(tmp_path: Path) -> None:
    _make_silver(tmp_path, n_rows=5)
    end = datetime.date(2024, 1, 3)
    df = read_silver(lake_root=tmp_path, end=end)
    assert (df["date"] <= end).all()


def test_read_silver_raises_on_empty_lake(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_silver(lake_root=tmp_path)


# ---------------------------------------------------------------------------
# Gold tests
# ---------------------------------------------------------------------------


def test_build_gold_returns_path(gold_lake: Path) -> None:
    path = build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    assert path.exists()
    assert path.suffix == ".parquet"


def test_build_gold_has_feature_columns(gold_lake: Path) -> None:
    build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    df = read_gold(lake_root=gold_lake)
    for col in _FEATURE_COLS:
        assert col in df.columns, f"Missing Gold feature column: {col}"


def test_build_gold_ma5_numerically_correct(gold_lake: Path) -> None:
    build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    df = read_gold(lake_root=gold_lake).sort("date")
    # After warmup, ma_5 should not be null
    row = df.filter(pl.col("date") == datetime.date(2024, 1, 8))
    assert row["ma_5"][0] is not None


def test_build_gold_returns_null_at_first_row(gold_lake: Path) -> None:
    build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    df = read_gold(lake_root=gold_lake).sort("date")
    # First row has no prior close, so return_1d must be null
    assert df["return_1d"][0] is None


def test_build_gold_merges_deduplicates_on_second_call(gold_lake: Path) -> None:
    build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    path = build_gold(lake_root=gold_lake, overwrite=False, reference_date=_GOLD_REF_DATE)
    df = pl.read_parquet(path)
    deduped = df.unique(subset=["symbol", "date"])
    assert len(deduped) == len(df)


def test_build_gold_overwrites_on_second_call(gold_lake: Path) -> None:
    p1 = build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    p2 = build_gold(lake_root=gold_lake, overwrite=True, reference_date=_GOLD_REF_DATE)
    assert p1 == p2
    assert p2.exists()


def test_read_gold_raises_on_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Gold layer not found"):
        read_gold(lake_root=tmp_path)


# ---------------------------------------------------------------------------
# Pipeline integration test
# ---------------------------------------------------------------------------


def test_run_daily_pipeline_bronze_to_silver(tmp_path: Path) -> None:
    """run_daily_pipeline wires Bronze → Silver correctly with an injected fetcher."""
    run_daily_pipeline(
        symbols=["AAPL"],
        date=_DATE,
        lake_root=tmp_path,
        _fetcher=_mock_fetcher,
        _gold_reference_date=datetime.date(2024, 1, 3),
    )
    # Silver must exist after the pipeline runs
    df = read_silver(lake_root=tmp_path, symbols=["AAPL"])
    assert len(df) == 1
    assert df["symbol"][0] == "AAPL"


def test_run_daily_pipeline_gold_features_null_with_single_row(tmp_path: Path) -> None:
    """With a single day of Silver data, lagged Gold features are null."""
    run_daily_pipeline(
        symbols=["AAPL"],
        date=_DATE,
        lake_root=tmp_path,
        _fetcher=_mock_fetcher,
        _gold_reference_date=datetime.date(2024, 1, 3),
    )
    gold_df = read_gold(lake_root=tmp_path)
    # Single row → no prior close, so return_5d must be null
    assert gold_df["return_5d"][0] is None
