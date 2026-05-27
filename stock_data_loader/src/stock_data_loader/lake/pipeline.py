"""Daily data pipeline: Bronze → Silver → Gold.

Run once (plain Python):
    python -m stock_data_loader.lake.pipeline

Schedule with Prefect (run every weekday at 06:00 ET):
    uv add prefect
    python -m stock_data_loader.lake.pipeline --serve

Delta Lake / Apache Iceberg note
---------------------------------
The Bronze/Silver/Gold contract is storage-agnostic.  To add ACID
transactions, schema evolution, and time-travel, replace the
``write_parquet`` calls with ``delta-rs`` (Delta Lake) or ``pyiceberg``
(Apache Iceberg).  The layer functions stay the same; only the I/O
backend changes.

    # Delta Lake example (requires: uv add deltalake)
    from deltalake import write_deltalake
    write_deltalake(str(path.parent), df.to_pandas(), mode="append")

    # Iceberg example (requires: uv add pyiceberg)
    table.append(df.to_arrow())
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Callable
from pathlib import Path

import polars as pl

from stock_data_loader.lake.bronze import ingest_bronze
from stock_data_loader.lake.gold import build_gold
from stock_data_loader.lake.silver import promote_silver

logger = logging.getLogger(__name__)

_DEFAULT_SYMBOLS = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
_DEFAULT_LAKE_ROOT = Path("./lake")


def run_daily_pipeline(
    symbols: list[str] | None = None,
    date: datetime.date | None = None,
    *,
    lake_root: str | Path = _DEFAULT_LAKE_ROOT,
    source: str = "yfinance",
    overwrite: bool = False,
    _fetcher: Callable[[str, datetime.date], pl.DataFrame] | None = None,
    _gold_reference_date: datetime.date | None = None,
) -> None:
    """Run one full Bronze → Silver → Gold refresh for *date*.

    Args:
        symbols: Symbols to ingest; defaults to a curated S&P 500 sample.
        date: Trading date (defaults to today).
        lake_root: Root directory of the data lake.
        source: Data source for Bronze ingestion.
        overwrite: Replace existing layer files when ``True``.
        _fetcher: Injected fetcher for testing; bypasses yfinance.
        _gold_reference_date: Reference date for Gold lookback (testing only).
    """
    syms = symbols or _DEFAULT_SYMBOLS
    dt = date or datetime.date.today()
    root = Path(lake_root)

    logger.info("Bronze: ingesting %d symbol(s) for %s …", len(syms), dt)
    bronze_paths = ingest_bronze(
        syms, dt, lake_root=root, source=source, overwrite=overwrite, _fetcher=_fetcher
    )
    logger.info("Bronze: wrote %d file(s)", len(bronze_paths))

    logger.info("Silver: promoting %s …", dt)
    silver_paths = promote_silver(dt, lake_root=root, source=source, overwrite=overwrite)
    logger.info("Silver: wrote %d file(s)", len(silver_paths))

    logger.info("Gold: rebuilding feature table …")
    gold_path = build_gold(
        lake_root=root, overwrite=overwrite, reference_date=_gold_reference_date
    )
    logger.info("Gold: wrote %s", gold_path)


# ---------------------------------------------------------------------------
# Optional Prefect flow (requires: uv add prefect)
# ---------------------------------------------------------------------------


def _build_prefect_flow() -> object:
    """Wrap run_daily_pipeline as a Prefect @flow with typed tasks."""
    from prefect import flow, task  # type: ignore[import-untyped]

    @task(name="ingest-bronze")  # type: ignore[misc]
    def _bronze_task(
        symbols: list[str],
        date: datetime.date,
        lake_root: Path,
        source: str,
        overwrite: bool,
    ) -> list[Path]:
        return ingest_bronze(symbols, date, lake_root=lake_root, source=source, overwrite=overwrite)

    @task(name="promote-silver")  # type: ignore[misc]
    def _silver_task(
        date: datetime.date, lake_root: Path, source: str, overwrite: bool
    ) -> list[Path]:
        return promote_silver(date, lake_root=lake_root, source=source, overwrite=overwrite)

    @task(name="build-gold")  # type: ignore[misc]
    def _gold_task(lake_root: Path, overwrite: bool) -> Path:
        return build_gold(lake_root=lake_root, overwrite=overwrite)

    @flow(name="daily-stock-pipeline")  # type: ignore[misc]
    def daily_pipeline(
        symbols: list[str] | None = None,
        date: datetime.date | None = None,
        lake_root: str = str(_DEFAULT_LAKE_ROOT),
        source: str = "yfinance",
        overwrite: bool = False,
    ) -> None:
        """Prefect-orchestrated Bronze → Silver → Gold pipeline."""
        syms = symbols or _DEFAULT_SYMBOLS
        dt = date or datetime.date.today()
        root = Path(lake_root)
        _bronze_task(syms, dt, root, source, overwrite)
        _silver_task(dt, root, source, overwrite)
        _gold_task(root, overwrite)

    return daily_pipeline


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Daily stock data pipeline (Bronze→Silver→Gold)")
    parser.add_argument("--symbols", nargs="+", default=None, help="Ticker symbols to ingest")
    parser.add_argument("--date", type=datetime.date.fromisoformat, default=None)
    parser.add_argument("--lake-root", default=str(_DEFAULT_LAKE_ROOT))
    parser.add_argument("--source", default="yfinance")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start a Prefect deployment scheduled for 06:00 ET on weekdays (requires prefect)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.serve:
        from prefect.schedules import CronSchedule  # type: ignore[import-untyped]

        prefect_flow = _build_prefect_flow()
        prefect_flow.serve(  # type: ignore[union-attr]
            name="daily-stock-pipeline-deployment",
            schedule=CronSchedule(cron="0 6 * * 1-5", timezone="America/New_York"),
        )
    else:
        run_daily_pipeline(
            symbols=args.symbols,
            date=args.date,
            lake_root=args.lake_root,
            source=args.source,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
