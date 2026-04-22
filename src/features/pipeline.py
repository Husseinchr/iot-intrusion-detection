import joblib
import pandas as pd
from pathlib import Path
from omegaconf import DictConfig
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.transformers import ClipTransformer, FeatureEngineeringTransformer, LogTransformer


def build_pipeline(cfg: DictConfig) -> Pipeline:
    numeric_features: list[str] = list(cfg.numeric)
    skewed_features: list[str] = list(cfg.get("skewed", []))
    clip_lower: float = float(cfg.get("clip_lower_pct", 1.0))
    clip_upper: float = float(cfg.get("clip_upper_pct", 99.0))

    standard_only = [f for f in numeric_features if f not in skewed_features]

    transformers = [
        (
            "numeric",
            Pipeline([
                ("clip", ClipTransformer(lower=clip_lower, upper=clip_upper)),
                ("scaler", StandardScaler()),
            ]),
            standard_only,
        ),
    ]

    if skewed_features:
        transformers.append((
            "skewed",
            Pipeline([
                ("log", LogTransformer()),
                ("clip", ClipTransformer(lower=clip_lower, upper=clip_upper)),
                ("scaler", StandardScaler()),
            ]),
            skewed_features,
        ))

    column_transformer = ColumnTransformer(transformers=transformers, remainder="drop")

    return Pipeline([
        ("engineer", FeatureEngineeringTransformer()),
        ("transform", column_transformer),
    ])


def fit_pipeline(pipeline: Pipeline, X_train: pd.DataFrame) -> Pipeline:
    pipeline.fit(X_train)
    return pipeline


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_pipeline(path: Path) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline file not found: {path}")
    return joblib.load(path)
