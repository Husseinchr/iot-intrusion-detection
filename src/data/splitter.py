import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_parquet(output_dir / "train.parquet", index=False, compression="zstd")
    val.to_parquet(output_dir / "val.parquet", index=False, compression="zstd")
    test.to_parquet(output_dir / "test.parquet", index=False, compression="zstd")

    logger.info(
        "Parquet splits saved — train=%d, val=%d, test=%d",
        len(train),
        len(val),
        len(test),
    )
