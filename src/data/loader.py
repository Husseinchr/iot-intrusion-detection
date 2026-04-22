import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_sampled(
    path: Path,
    label_column: str,
    max_rows_per_class: int,
    seed: int = 42,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    seed_fraction = (seed % 1000) / 1000.0

    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='4GB'")
        con.execute("SET threads=4")
        con.execute(f"SELECT setseed({seed_fraction})")
        df = con.execute(f"""
            WITH ranked AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY "{label_column}"
                           ORDER BY random()
                       ) AS _rn,
                       COUNT(*) OVER (
                           PARTITION BY "{label_column}"
                       ) AS _class_count
                FROM read_parquet('{path}')
            )
            SELECT * EXCLUDE (_rn, _class_count)
            FROM ranked
            WHERE _class_count <= {max_rows_per_class} OR _rn <= {max_rows_per_class}
        """).df()
    finally:
        con.close()

    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d rows with NaN/inf values from %s", dropped, path.name)

    logger.info(
        "Loaded %s (sampled) — %d rows (max %d/class)",
        path.name, len(df), max_rows_per_class,
    )
    return df


def load_full(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET threads=4")
    df = con.execute(f"SELECT * FROM read_parquet('{path}')").df()
    con.close()
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d rows with NaN/inf values from %s", dropped, path.name)
    logger.info("Loaded %s — %d rows", path.name, len(df))
    return df
