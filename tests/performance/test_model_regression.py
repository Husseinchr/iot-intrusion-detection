import os
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.serving.predictor import Predictor

MODEL_ARTIFACT_PATH = os.environ.get("MODEL_ARTIFACT_PATH", "")
TEST_SPLIT_PATH = os.environ.get("TEST_SPLIT_PATH", "")
PIPELINE_PATH = os.environ.get("PIPELINE_PATH", "")
MIN_ACCEPTABLE_F1 = float(os.environ.get("MIN_F1", "0.70"))


def _env_vars_set() -> bool:
    return bool(MODEL_ARTIFACT_PATH and TEST_SPLIT_PATH and PIPELINE_PATH)


@pytest.mark.skipif(not _env_vars_set(), reason="MODEL_ARTIFACT_PATH, TEST_SPLIT_PATH, PIPELINE_PATH not set")
def test_macro_f1_meets_threshold() -> None:
    predictor = Predictor()
    predictor.load_artifact(Path(MODEL_ARTIFACT_PATH))
    predictor.load_feature_pipeline(Path(PIPELINE_PATH))

    df = pd.read_parquet(TEST_SPLIT_PATH)
    label_col = "Label"
    feature_cols = [c for c in df.columns if c != label_col]
    y_true = df[label_col].tolist()

    y_pred = [
        predictor.predict(row).label
        for row in df[feature_cols].to_dict(orient="records")
    ]

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    assert macro_f1 >= MIN_ACCEPTABLE_F1, (
        f"Macro-F1 {macro_f1:.4f} is below threshold {MIN_ACCEPTABLE_F1:.4f}"
    )
