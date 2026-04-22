import logging
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

MERGED_CSV_GLOB = "Merged*.csv"
TRAIN_FILE_COUNT = 50
VAL_FILE_COUNT = 7


def prepare_splits(
    merged_dir: Path,
    splits_dir: Path,
    label_column: str = "Label",
    train_file_count: int = TRAIN_FILE_COUNT,
    val_file_count: int = VAL_FILE_COUNT,
) -> None:
    merged_dir = Path(merged_dir)
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(merged_dir.glob(MERGED_CSV_GLOB))
    if not all_files:
        raise FileNotFoundError(f"No CSV files matching '{MERGED_CSV_GLOB}' in {merged_dir}")

    n = len(all_files)
    test_file_count = n - train_file_count - val_file_count
    if test_file_count <= 0:
        raise ValueError(
            f"Not enough files ({n}) for train={train_file_count} + val={val_file_count} + test≥1"
        )

    split_files: dict[str, list[Path]] = {
        "train": all_files[:train_file_count],
        "val": all_files[train_file_count : train_file_count + val_file_count],
        "test": all_files[train_file_count + val_file_count :],
    }

    logger.info(
        "File-based split — train=%d files, val=%d files, test=%d files",
        len(split_files["train"]),
        len(split_files["val"]),
        len(split_files["test"]),
    )

    con = duckdb.connect()
    try:
        for split_name, files in split_files.items():
            output_path = splits_dir / f"{split_name}.parquet"
            _write_parquet(con, files, output_path, label_column)
            row_count = duckdb.read_parquet(str(output_path)).count("*").fetchone()[0]
            logger.info("Wrote %s → %s (%s rows)", split_name, output_path, f"{row_count:,}")
    finally:
        con.close()


def _write_parquet(
    con: duckdb.DuckDBPyConnection,
    files: list[Path],
    output_path: Path,
    label_column: str,
) -> None:
    file_list = ", ".join(f"'{f}'" for f in files)
    con.execute(f"""
        COPY (
            SELECT * FROM read_csv_auto(
                [{file_list}],
                header        = true,
                ignore_errors = true,
                types         = {{'{label_column}': 'VARCHAR'}}
            )
            WHERE "{label_column}" IS NOT NULL
        )
        TO '{output_path}' (
            FORMAT       PARQUET,
            COMPRESSION  'zstd',
            ROW_GROUP_SIZE 100000
        )
    """)
