"""Parquet storage backed by DuckDB for efficient partitioned reads/writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import polars as pl


def save_parquet(
    df: pl.DataFrame,
    base_dir: str | Path,
    *,
    partition_by: list[str] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Write *df* to Parquet files under *base_dir*, optionally partitioned.

    Each unique combination of *partition_by* values is written to its own
    sub-directory using Hive-style naming (``col=value/data.parquet``).
    When *partition_by* is ``None`` (the default) a single ``data.parquet``
    is written directly inside *base_dir*.

    Args:
        df: Cleaned DataFrame to persist.
        base_dir: Root output directory (created if absent).
        partition_by: Column names to partition on, e.g. ``["symbol"]``.
        overwrite: When ``True`` existing files are replaced; otherwise
            existing data is merged (deduplication by ``symbol`` + ``date``).

    Returns:
        List of :class:`pathlib.Path` objects for every file written.

    Raises:
        ValueError: When a *partition_by* column is not present in *df*.
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    partition_by = partition_by or []
    _missing = [c for c in partition_by if c not in df.columns]
    if _missing:
        raise ValueError(f"Partition columns not found in DataFrame: {_missing}")

    if not partition_by:
        return [_write_single(df, base_dir / "data.parquet", overwrite=overwrite)]

    written: list[Path] = []
    for keys, group in _iter_groups(df, partition_by):
        part_path = _hive_path(base_dir, partition_by, keys)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        written.append(_write_single(group, part_path, overwrite=overwrite))

    return written


def query_parquet(
    base_dir: str | Path,
    sql: str | None = None,
    *,
    filters: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Query Parquet files under *base_dir* using DuckDB.

    When *sql* is provided it is executed against a virtual table named
    ``stock_data`` that covers all ``.parquet`` files recursively.
    When *filters* is provided a simple ``WHERE col = val [AND ...]``
    clause is appended automatically (only when *sql* is ``None``).

    Args:
        base_dir: Directory that contains Parquet files (recursively scanned).
        sql: Optional SQL query referencing the ``stock_data`` table.
        filters: Optional ``{column: value}`` equality filters applied when
            *sql* is ``None``.

    Returns:
        Query result as a :class:`polars.DataFrame`.

    Raises:
        FileNotFoundError: When no Parquet files exist under *base_dir*.
    """
    base_dir = Path(base_dir)
    parquet_files = sorted(base_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {base_dir}")

    glob_pattern = str(base_dir / "**" / "*.parquet").replace("\\", "/")

    con = duckdb.connect()
    con.execute(
        f"CREATE VIEW stock_data AS SELECT * FROM read_parquet('{glob_pattern}', hive_partitioning=true)"
    )

    if sql is not None:
        query = sql
    else:
        where_clause = _build_where(filters or {})
        query = f"SELECT * FROM stock_data{where_clause}"

    result = con.sql(query).pl()
    con.close()
    assert isinstance(result, pl.DataFrame)
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_single(df: pl.DataFrame, path: Path, *, overwrite: bool) -> Path:
    if path.exists() and not overwrite:
        existing = pl.read_parquet(path)
        df = _merge_and_dedup(existing, df)
    df.write_parquet(path, compression="snappy")
    return path


def _merge_and_dedup(existing: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
    combined = pl.concat([existing, new], how="diagonal_relaxed")
    dedup_keys = [c for c in ["symbol", "date"] if c in combined.columns]
    if dedup_keys:
        combined = combined.unique(subset=dedup_keys, keep="last", maintain_order=True)
    return combined.sort([c for c in ["symbol", "date"] if c in combined.columns])


def _iter_groups(
    df: pl.DataFrame, partition_by: list[str]
) -> list[tuple[tuple[Any, ...], pl.DataFrame]]:
    unique_combos = df.select(partition_by).unique(maintain_order=True)
    result: list[tuple[tuple[Any, ...], pl.DataFrame]] = []
    for row in unique_combos.iter_rows():
        mask = pl.lit(True)
        for col, val in zip(partition_by, row, strict=True):
            mask = mask & (pl.col(col) == val)
        result.append((tuple(row), df.filter(mask)))
    return result


def _hive_path(base: Path, cols: list[str], vals: tuple[Any, ...]) -> Path:
    parts = [f"{c}={v}" for c, v in zip(cols, vals, strict=True)]
    return base.joinpath(*parts) / "data.parquet"


def _build_where(filters: dict[str, Any]) -> str:
    if not filters:
        return ""
    clauses = [f"{col} = {_quote(val)}" for col, val in filters.items()]
    return " WHERE " + " AND ".join(clauses)


def _quote(val: Any) -> str:
    if isinstance(val, str):
        escaped = val.replace("'", "''")
        return f"'{escaped}'"
    return str(val)
