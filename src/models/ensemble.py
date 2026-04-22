import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.models.base import BaseModel

_TRAIN_F1_SAMPLE = 50_000
_PREDICT_CHUNK = 200_000
_SKLEARN_PARALLEL_WARNING = ".*sklearn.utils.parallel.delayed.*"


class RandomForestModel(BaseModel):

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int | None = 20,
        min_samples_leaf: int = 6,
        max_features: str | float = "log2",
        max_samples: float | None = 0.8,
        n_jobs: int = -1,
        random_state: int = 42,
    ):
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._min_samples_leaf = min_samples_leaf
        self._max_features = max_features
        self._max_samples = max_samples
        self._n_jobs = n_jobs
        self._random_state = random_state
        self._model: RandomForestClassifier | None = None
        self._classes: np.ndarray | None = None

    @property
    def classes_(self) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._classes

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        import mlflow
        self._model = RandomForestClassifier(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            min_samples_leaf=self._min_samples_leaf,
            max_features=self._max_features,
            max_samples=self._max_samples,
            class_weight="balanced_subsample",
            n_jobs=self._n_jobs,
            random_state=self._random_state,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_SKLEARN_PARALLEL_WARNING)
            self._model.fit(X, y)
        self._classes = self._model.classes_

        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=min(_TRAIN_F1_SAMPLE, len(X)), replace=False)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_SKLEARN_PARALLEL_WARNING)
            y_pred_sample = self._model.predict(X.iloc[idx])
        train_f1 = f1_score(y.iloc[idx], y_pred_sample, average="macro", zero_division=0)
        mlflow.log_metric("train_macro_f1", train_f1)

    def predict_proba(self, X: pd.DataFrame, chunk_size: int = _PREDICT_CHUNK) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_SKLEARN_PARALLEL_WARNING)
            if len(X) <= chunk_size:
                return self._model.predict_proba(X)
            chunks = []
            for start in range(0, len(X), chunk_size):
                chunks.append(self._model.predict_proba(X.iloc[start : start + chunk_size]))
        return np.vstack(chunks)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "classes": self._classes}, path)

    @classmethod
    def load(cls, path: Path) -> "RandomForestModel":
        data = joblib.load(Path(path))
        instance = cls.__new__(cls)
        instance._model = data["model"]
        instance._classes = data["classes"]
        instance._n_estimators = instance._model.n_estimators
        instance._max_depth = instance._model.max_depth
        instance._min_samples_leaf = instance._model.min_samples_leaf
        instance._max_features = instance._model.max_features
        instance._max_samples = instance._model.max_samples
        instance._n_jobs = instance._model.n_jobs
        instance._random_state = instance._model.random_state
        return instance


class XGBoostModel(BaseModel):

    def __init__(
        self,
        n_estimators: int = 400,
        max_depth: int = 7,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.5,
        colsample_bylevel: float = 0.7,
        min_child_weight: int = 10,
        reg_alpha: float = 0.05,
        reg_lambda: float = 1.0,
        n_jobs: int = -1,
        random_state: int = 42,
    ):
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._learning_rate = learning_rate
        self._subsample = subsample
        self._colsample_bytree = colsample_bytree
        self._colsample_bylevel = colsample_bylevel
        self._min_child_weight = min_child_weight
        self._reg_alpha = reg_alpha
        self._reg_lambda = reg_lambda
        self._n_jobs = n_jobs
        self._random_state = random_state
        self._model: XGBClassifier | None = None
        self._label_encoder: LabelEncoder = LabelEncoder()
        self._classes: np.ndarray | None = None

    @property
    def classes_(self) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._classes

    def _compute_sample_weight(self, y_encoded: np.ndarray) -> np.ndarray:
        classes, counts = np.unique(y_encoded, return_counts=True)
        total = len(y_encoded)
        n_classes = len(classes)
        weight_map = {c: total / (n_classes * cnt) for c, cnt in zip(classes, counts)}
        return np.array([weight_map[label] for label in y_encoded])

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = None,
    ) -> None:
        import mlflow
        y_encoded = self._label_encoder.fit_transform(y)
        self._classes = self._label_encoder.classes_

        n_classes = len(self._classes)
        sample_weight = None
        scale_pos_weight = None

        if n_classes == 2:
            neg_count = np.sum(y_encoded == 0)
            pos_count = np.sum(y_encoded == 1)
            scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
        else:
            sample_weight = self._compute_sample_weight(y_encoded)

        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"

        self._model = XGBClassifier(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            learning_rate=self._learning_rate,
            subsample=self._subsample,
            colsample_bytree=self._colsample_bytree,
            colsample_bylevel=self._colsample_bylevel,
            min_child_weight=self._min_child_weight,
            reg_alpha=self._reg_alpha,
            reg_lambda=self._reg_lambda,
            n_jobs=self._n_jobs,
            random_state=self._random_state,
            tree_method="hist",
            eval_metric="mlogloss",
            objective=objective,
            scale_pos_weight=scale_pos_weight,
            num_class=n_classes if n_classes > 2 else None,
            early_stopping_rounds=early_stopping_rounds,
        )

        fit_kwargs: dict = {"sample_weight": sample_weight}
        if X_val is not None and y_val is not None and early_stopping_rounds is not None:
            y_val_encoded = self._label_encoder.transform(y_val)
            fit_kwargs["eval_set"] = [(X_val, y_val_encoded)]
            fit_kwargs["verbose"] = False

        self._model.fit(X, y_encoded, **fit_kwargs)

        if early_stopping_rounds is not None and self._model.best_iteration is not None:
            mlflow.log_metric("best_iteration", self._model.best_iteration)

        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=min(_TRAIN_F1_SAMPLE, len(X)), replace=False)
        raw_pred = self._model.predict(X.iloc[idx])
        y_pred_labels = self._label_encoder.inverse_transform(raw_pred)
        train_f1 = f1_score(y.iloc[idx], y_pred_labels, average="macro", zero_division=0)
        mlflow.log_metric("train_macro_f1", train_f1)

    def predict_proba(self, X: pd.DataFrame, chunk_size: int = _PREDICT_CHUNK) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        if len(X) <= chunk_size:
            proba = self._model.predict_proba(X)
            if proba.ndim == 1:
                proba = np.column_stack([1 - proba, proba])
            return proba
        chunks = []
        for start in range(0, len(X), chunk_size):
            p = self._model.predict_proba(X.iloc[start : start + chunk_size])
            if p.ndim == 1:
                p = np.column_stack([1 - p, p])
            chunks.append(p)
        return np.vstack(chunks)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self._model,
                "label_encoder": self._label_encoder,
                "classes": self._classes,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "XGBoostModel":
        data = joblib.load(Path(path))
        instance = cls.__new__(cls)
        instance._model = data["model"]
        instance._label_encoder = data["label_encoder"]
        instance._classes = data["classes"]
        params = instance._model.get_params()
        instance._n_estimators = params.get("n_estimators", 400)
        instance._max_depth = params.get("max_depth", 7)
        instance._learning_rate = params.get("learning_rate", 0.05)
        instance._subsample = params.get("subsample", 0.8)
        instance._colsample_bytree = params.get("colsample_bytree", 0.5)
        instance._colsample_bylevel = params.get("colsample_bylevel", 0.7)
        instance._min_child_weight = params.get("min_child_weight", 10)
        instance._reg_alpha = params.get("reg_alpha", 0.05)
        instance._reg_lambda = params.get("reg_lambda", 1.0)
        instance._n_jobs = params.get("n_jobs", -1)
        instance._random_state = params.get("random_state", 42)
        return instance
