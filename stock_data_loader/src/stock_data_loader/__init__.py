"""stock_data_loader – load, clean and store stock market data."""

from stock_data_loader.cleaner import clean
from stock_data_loader.lake.bronze import ingest_bronze, read_bronze
from stock_data_loader.lake.gold import build_gold, read_gold
from stock_data_loader.lake.pipeline import run_daily_pipeline
from stock_data_loader.lake.silver import promote_silver, read_silver
from stock_data_loader.loader import load_api, load_csv
from stock_data_loader.storage import query_parquet, save_parquet

__all__ = [
    "clean",
    "load_api",
    "load_csv",
    "query_parquet",
    "save_parquet",
    "ingest_bronze",
    "read_bronze",
    "promote_silver",
    "read_silver",
    "build_gold",
    "read_gold",
    "run_daily_pipeline",
]
