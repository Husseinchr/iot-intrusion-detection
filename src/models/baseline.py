from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.models.base import BaseModel

_TRAIN_F1_SAMPLE = 50_000
_PREDICT_CHUNK = 200_000


class LogisticRegressionModel(BaseModel):

    def __init__(
        self,
        C: float = 0.1,
        max_iter: int = 3000,
        solver: str = "saga",
        l1_ratio: float = 1.0,
        tol: float = 1e-3,
    ):
        self._C = C
        self._max_iter = max_iter
        self._solver = solver
        self._l1_ratio = l1_ratio
        self._tol = tol
        self._model: LogisticRegression | None = None
        self._classes: np.ndarray | None = None

    @property
    def classes_(self) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._classes

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        import mlflow
        self._model = LogisticRegression(
            C=self._C,
            max_iter=self._max_iter,
            solver=self._solver,
            l1_ratio=self._l1_ratio,
            tol=self._tol,
            class_weight="balanced",
        )
        self._model.fit(X, y)
        self._classes = self._model.classes_

        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=min(_TRAIN_F1_SAMPLE, len(X)), replace=False)
        train_f1 = f1_score(y.iloc[idx], self.predict(X.iloc[idx]), average="macro", zero_division=0)
        mlflow.log_metric("train_macro_f1", train_f1)

    def predict_proba(self, X: pd.DataFrame, chunk_size: int = _PREDICT_CHUNK) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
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
    def load(cls, path: Path) -> "LogisticRegressionModel":
        data = joblib.load(Path(path))
        instance = cls.__new__(cls)
        instance._model = data["model"]
        instance._classes = data["classes"]
        instance._C = instance._model.C
        instance._max_iter = instance._model.max_iter
        instance._solver = instance._model.solver
        instance._l1_ratio = instance._model.l1_ratio
        instance._tol = instance._model.tol
        return instance
