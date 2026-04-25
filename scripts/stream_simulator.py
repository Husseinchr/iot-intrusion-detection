import logging
import time
from collections import Counter
from pathlib import Path

import hydra
import pandas as pd
import requests
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

LABEL_COLUMN = "Label"


def _load_records(splits_dir: str, max_records: int) -> list[dict]:
    test_path = Path(splits_dir) / "test.parquet"
    df = pd.read_parquet(test_path)
    feature_cols = [c for c in df.columns if c != LABEL_COLUMN]
    df = df[feature_cols].head(max_records)
    return df.to_dict(orient="records")


def _chunk(records: list[dict], size: int) -> list[list[dict]]:
    return [records[i : i + size] for i in range(0, len(records), size)]


@hydra.main(config_path="../configs", config_name="data", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    endpoint_url: str = cfg.get("endpoint_url", "http://localhost:8000")
    batch_size: int = int(cfg.get("batch_size", 64))
    delay_seconds: float = float(cfg.get("delay_seconds", 0.1))
    max_records: int = int(cfg.get("max_records", 10500))
    window_size: int = int(cfg.get("window_size", 10000))
    predict_url = f"{endpoint_url.rstrip('/')}/v1/batch-predict"

    records = _load_records(cfg.splits_dir, max_records)
    batches = _chunk(records, batch_size)
    logger.info(
        "Loaded %d records → %d batches of %d. Window fills at %d. Streaming to %s",
        len(records), len(batches), batch_size, window_size, predict_url,
    )

    session = requests.Session()
    total_sent = 0
    success_count = 0
    error_count = 0
    label_counter: Counter = Counter()

    for batch in batches:
        try:
            payload = {"records": [{"features": r} for r in batch]}
            response = session.post(predict_url, json=payload, timeout=30)
            response.raise_for_status()
            for pred in response.json().get("predictions", []):
                label = pred.get("label", "unknown")
                label_counter[label] += 1
                success_count += 1
        except requests.RequestException as exc:
            logger.error("POST failed: %s", exc)
            error_count += len(batch)

        total_sent += len(batch)
        if total_sent % 1000 < batch_size:
            pct = min(100, round(total_sent / window_size * 100))
            logger.info("Buffer fill: %d%% (%d / %d predictions sent)", pct, total_sent, window_size)

        time.sleep(delay_seconds)

    logger.info("Done — sent=%d success=%d errors=%d", total_sent, success_count, error_count)
    logger.info("Predicted class distribution: %s", dict(label_counter.most_common()))


if __name__ == "__main__":
    main()
