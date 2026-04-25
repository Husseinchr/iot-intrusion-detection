"""
One-shot script: compute macro precision & recall for each trained model
on a 50K-row val sample, then patch the values into metadata.json.
Run from repo root: python scripts/patch_metadata_metrics.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.baseline import LogisticRegressionModel
from src.models.ensemble import RandomForestModel, XGBoostModel
from src.models.neural import MLPModel
from src.features.pipeline import load_pipeline

MODELS = {
    "lr": LogisticRegressionModel,
    "rf": RandomForestModel,
    "xgb": XGBoostModel,
    "mlp": MLPModel,
}

MODELS_DIR = ROOT / "models"
VAL_PATH = ROOT / "data" / "splits" / "val.parquet"
PIPELINE_PATH = MODELS_DIR / "pipeline.pkl"
LABEL_COL = "Label"
SAMPLE_SIZE = 50_000
SEED = 42


def _load_val(pipeline) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(VAL_PATH)
    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=SEED)
    y = df[LABEL_COL]
    X = df.drop(columns=[LABEL_COL]).astype(np.float32)
    feature_names = list(pipeline.get_feature_names_out())
    X_t = pd.DataFrame(pipeline.transform(X), columns=feature_names, dtype=np.float32)
    X_t = X_t.fillna(0.0)
    return X_t, y


def main() -> None:
    pipeline = load_pipeline(PIPELINE_PATH)
    print(f"Pipeline loaded from {PIPELINE_PATH}")

    X_val, y_val = _load_val(pipeline)
    print(f"Val set: {len(X_val)} rows, {len(y_val.unique())} classes")

    for name, model_cls in MODELS.items():
        model_dir = MODELS_DIR / name
        model_path = model_dir / "model.pkl"
        metadata_path = model_dir / "metadata.json"

        if not model_path.exists():
            print(f"[{name}] model.pkl not found — skipping")
            continue

        model = model_cls.load(model_path)
        print(f"[{name}] Predicting on {len(X_val)} samples …")

        y_pred = model.predict(X_val)

        macro_precision = float(precision_score(y_val, y_pred, average="macro", zero_division=0))
        macro_recall = float(recall_score(y_val, y_pred, average="macro", zero_division=0))

        print(f"[{name}] macro_precision={macro_precision:.6f}  macro_recall={macro_recall:.6f}")

        with open(metadata_path, "r") as f:
            meta = json.load(f)

        meta["val_macro_precision"] = round(macro_precision, 6)
        meta["val_macro_recall"] = round(macro_recall, 6)

        keys_order = [
            "model_version", "trained_at", "model_type",
            "val_macro_f1", "val_macro_precision", "val_macro_recall",
            "val_fpr_benign", "classes", "class_count", "feature_count", "config",
        ]
        ordered = {k: meta[k] for k in keys_order if k in meta}
        ordered.update({k: meta[k] for k in meta if k not in ordered})

        with open(metadata_path, "w") as f:
            json.dump(ordered, f, indent=2)

        print(f"[{name}] metadata.json patched ✓")


if __name__ == "__main__":
    main()
