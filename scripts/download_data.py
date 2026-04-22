import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.data.downloader import prepare_splits

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="data", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    merged_dir = Path(cfg.merged_csv_dir)
    splits_dir = Path(cfg.splits_dir)

    if not merged_dir.exists():
        raise FileNotFoundError(
            f"Merged CSV directory not found: {merged_dir}\n"
            "Download the CICIoT2023 dataset from https://www.unb.ca/cic/datasets/iotdataset-2023.html"
            " and place the MERGED_CSV folder at the path above."
        )

    logger.info("Preparing Parquet splits from %s → %s", merged_dir, splits_dir)

    prepare_splits(
        merged_dir=merged_dir,
        splits_dir=splits_dir,
        label_column=cfg.label_column,
        train_file_count=int(cfg.train_file_count),
        val_file_count=int(cfg.val_file_count),
    )

    logger.info("Data preparation complete. Splits saved to %s", splits_dir)


if __name__ == "__main__":
    main()
