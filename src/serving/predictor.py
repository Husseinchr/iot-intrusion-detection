import json
import logging
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.models.base import BaseModel
from src.models.baseline import LogisticRegressionModel
from src.models.ensemble import RandomForestModel, XGBoostModel
from src.models.neural import MLPModel
from src.monitoring.drift import StreamingDriftMonitor
from src.serving.metrics import PREDICTION_CONFIDENCE, PREDICTIONS_TOTAL
from src.serving.schemas import CICIOT2023_FEATURES, DriftResponse, ExplainResponse, PredictResponse

logger = logging.getLogger(__name__)

_MODEL_REGISTRY: list[type[BaseModel]] = [
    LogisticRegressionModel,
    RandomForestModel,
    XGBoostModel,
    MLPModel,
]


class Predictor:

    def __init__(self) -> None:
        self._model: BaseModel | None = None
        self._pipeline = None
        self._model_type: str = "none"
        self._lock = threading.Lock()
        self._predictions_per_class: dict[str, int] = {}
        self._total_predictions: int = 0
        self._metadata: dict = {}
        self._drift_monitor: StreamingDriftMonitor | None = None

    def load_artifact(self, path: Path) -> None:
        path = Path(path)
        loaded: BaseModel | None = None
        for model_cls in _MODEL_REGISTRY:
            try:
                loaded = model_cls.load(path)
                self._model_type = model_cls.__name__
                break
            except Exception:
                continue
        if loaded is None:
            logger.error("Failed to load model artifact from %s with any known model class.", path)
            raise RuntimeError(f"Could not load model artifact from {path} with any known model class.")
        self._model = loaded
        logger.info("Model loaded successfully from %s as %s.", path, self._model_type)

    def load_feature_pipeline(self, path: Path) -> None:
        self._pipeline = joblib.load(Path(path))

    def load_metadata(self, path: Path) -> None:
        path = Path(path)
        with open(path, "r") as f:
            self._metadata = json.load(f)

    def load_drift_monitor(self, monitor: StreamingDriftMonitor) -> None:
        self._drift_monitor = monitor
        logger.info("Streaming drift monitor attached.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_type(self) -> str:
        return self._model_type

    def _build_dataframe(self, features: dict[str, float]) -> pd.DataFrame:
        return pd.DataFrame([[features[f] for f in CICIOT2023_FEATURES]], columns=CICIOT2023_FEATURES)

    def _build_dataframe_batch(self, records: list[dict[str, float]]) -> pd.DataFrame:
        return pd.DataFrame(
            [[r[f] for f in CICIOT2023_FEATURES] for r in records],
            columns=CICIOT2023_FEATURES,
        )

    def _apply_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._pipeline is not None:
            transformed = self._pipeline.transform(df)
            cols = (
                self._pipeline.get_feature_names_out()
                if hasattr(self._pipeline, "get_feature_names_out")
                else df.columns
            )
            return pd.DataFrame(transformed, columns=cols)
        return df

    def predict(self, features: dict[str, float]) -> PredictResponse:
        if not self.is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded.")

        df = self._build_dataframe(features)
        df = self._apply_pipeline(df)

        proba: np.ndarray = self._model.predict_proba(df)
        classes = self._model.classes_
        idx = int(np.argmax(proba[0]))
        label = str(classes[idx])
        confidence = float(proba[0][idx])
        probabilities = {str(cls): float(p) for cls, p in zip(classes, proba[0])}

        PREDICTIONS_TOTAL.labels(label=label).inc()
        PREDICTION_CONFIDENCE.labels(label=label).observe(confidence)

        with self._lock:
            self._total_predictions += 1
            self._predictions_per_class[label] = self._predictions_per_class.get(label, 0) + 1

        if self._drift_monitor is not None:
            self._drift_monitor.update(df.values[0], label)

        return PredictResponse(label=label, confidence=confidence, probabilities=probabilities)

    def batch_predict(self, records: list[dict[str, float]]) -> list[PredictResponse]:
        if not self.is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded.")

        df = self._build_dataframe_batch(records)
        df = self._apply_pipeline(df)

        proba: np.ndarray = self._model.predict_proba(df)
        classes = self._model.classes_
        results: list[PredictResponse] = []

        feature_rows = df.values
        with self._lock:
            for i, row in enumerate(proba):
                idx = int(np.argmax(row))
                label = str(classes[idx])
                confidence = float(row[idx])
                probabilities = {str(cls): float(p) for cls, p in zip(classes, row)}
                PREDICTIONS_TOTAL.labels(label=label).inc()
                PREDICTION_CONFIDENCE.labels(label=label).observe(confidence)
                self._total_predictions += 1
                self._predictions_per_class[label] = self._predictions_per_class.get(label, 0) + 1
                results.append(PredictResponse(label=label, confidence=confidence, probabilities=probabilities))
                if self._drift_monitor is not None:
                    self._drift_monitor.update(feature_rows[i], label)

        return results

    def explain(self, features: dict[str, float]) -> ExplainResponse:
        if not self.is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded.")

        df = self._build_dataframe(features)
        df_transformed = self._apply_pipeline(df)

        proba: np.ndarray = self._model.predict_proba(df_transformed)
        classes = self._model.classes_
        idx = int(np.argmax(proba[0]))
        label = str(classes[idx])
        confidence = float(proba[0][idx])

        attributions: dict[str, float] = {}
        try:
            import shap
            inner = getattr(self._model, "_model", self._model)
            try:
                explainer = shap.TreeExplainer(inner)
                shap_values = explainer.shap_values(df_transformed)
                if isinstance(shap_values, list):
                    vals = shap_values[idx][0]
                else:
                    vals = shap_values[0]
                feature_names = list(df_transformed.columns)
                attributions = {str(feature_names[i]): float(vals[i]) for i in range(len(feature_names))}
            except Exception:
                try:
                    explainer = shap.Explainer(inner, df_transformed)
                    shap_values = explainer(df_transformed)
                    vals = shap_values.values[0]
                    if vals.ndim > 1:
                        vals = vals[:, idx]
                    feature_names = list(df_transformed.columns)
                    attributions = {str(feature_names[i]): float(vals[i]) for i in range(len(feature_names))}
                except Exception:
                    raise
        except Exception:
            n = len(CICIOT2023_FEATURES)
            equal = 1.0 / n
            attributions = {f: equal for f in CICIOT2023_FEATURES}

        top_features = sorted(attributions, key=lambda k: abs(attributions[k]), reverse=True)[:10]

        return ExplainResponse(
            label=label,
            confidence=confidence,
            feature_attributions=attributions,
            top_features=top_features,
        )

    def get_model_info(self) -> dict:
        classes: list[str] = []
        class_count = 0
        if self.is_loaded and hasattr(self._model, "classes_"):
            classes = [str(c) for c in self._model.classes_]
            class_count = len(classes)

        return {
            "model_type": self._model_type,
            "model_version": self._metadata.get("model_version", "unknown"),
            "trained_at": self._metadata.get("trained_at", "unknown"),
            "val_macro_f1": self._metadata.get("val_macro_f1", None),
            "feature_count": len(CICIOT2023_FEATURES),
            "class_count": class_count,
            "classes": classes,
        }

    def get_metrics(self) -> dict:
        with self._lock:
            return {
                "total_predictions": self._total_predictions,
                "predictions_per_class": dict(self._predictions_per_class),
            }

    def get_drift_status(self) -> DriftResponse:
        if self._drift_monitor is None:
            return DriftResponse(drift_detected=False, buffer_fill=0, buffer_size=0, details={})
        report = self._drift_monitor.check()
        return DriftResponse(
            drift_detected=report["drift_detected"],
            buffer_fill=report["buffer_fill"],
            buffer_size=report["buffer_size"],
            details=report["details"],
        )
