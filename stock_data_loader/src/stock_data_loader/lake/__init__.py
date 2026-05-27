"""Three-layer data lake: Bronze (raw) → Silver (clean) → Gold (features)."""

from stock_data_loader.lake.bronze import ingest_bronze, read_bronze
from stock_data_loader.lake.gold import build_gold, read_gold
from stock_data_loader.lake.pipeline import run_daily_pipeline
from stock_data_loader.lake.silver import promote_silver, read_silver

__all__ = [
    "ingest_bronze",
    "read_bronze",
    "promote_silver",
    "read_silver",
    "build_gold",
    "read_gold",
    "run_daily_pipeline",
]
