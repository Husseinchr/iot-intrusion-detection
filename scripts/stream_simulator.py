import logging
import time
from collections import Counter
from pathlib import Path

import duckdb
import hydra
import requests
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

LABEL_COLUMN = "Label"


def _load_test_records(splits_dir: str) -> list[dict[str, float]]:
    test_path = Path(splits_dir) / "test.parquet"
    con = duckdb.connect()
    try:
        df = duckdb.read_parquet(str(test_path)).df()
    finally:
        con.close()
    feature_cols = [c for c in df.columns if c != LABEL_COLUMN]
    return df[feature_cols].to_dict(orient="records")


def _chunk(records: list[dict[str, float]], size: int) -> list[list[dict[str, float]]]:
    return [records[i : i + size] for i in range(0, len(records), size)]


@hydra.main(config_path="../configs", config_name="data", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    endpoint_url: str = cfg.get("endpoint_url", "http://localhost:8000")
    batch_size: int = int(cfg.get("batch_size", 32))
    delay_seconds: float = float(cfg.get("delay_seconds", 0.1))
    predict_url = f"{endpoint_url.rstrip('/')}/v1/predict"

    records = _load_test_records(cfg.splits_dir)
    logger.info("Loaded %d test records. Streaming to %s", len(records), predict_url)

    session = requests.Session()
    total_sent = 0
    success_count = 0
    error_count = 0
    label_counter: Counter = Counter()

    for batch in _chunk(records, batch_size):
        for record in batch:
            total_sent += 1
            try:
                response = session.post(predict_url, json={"features": record}, timeout=10)
                response.raise_for_status()
                label = response.json().get("label", "unknown")
                label_counter[label] += 1
                success_count += 1
            except requests.RequestException as exc:
                logger.error("POST failed: %s", exc)
                error_count += 1

        time.sleep(delay_seconds)

    logger.info("Simulation complete — sent=%d success=%d errors=%d", total_sent, success_count, error_count)
    logger.info("Response class distribution: %s", dict(label_counter.most_common()))


if __name__ == "__main__":
    main()
