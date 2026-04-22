from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import BaseModel

_TRAIN_F1_SAMPLE = 50_000
_PREDICT_CHUNK = 100_000
_VAL_CHUNK = 50_000


class _MLP(nn.Module):

    def __init__(self, input_dim: int, hidden_sizes: list[int], output_dim: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPModel(BaseModel):

    def __init__(
        self,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.15,
        device: str | None = None,
    ):
        self._hidden_sizes = hidden_sizes if hidden_sizes is not None else [512, 256, 128, 64]
        self._dropout = dropout
        self._device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self._net: _MLP | None = None
        self._label_encoder: LabelEncoder = LabelEncoder()
        self._classes: np.ndarray | None = None
        self._input_dim: int | None = None
        self._output_dim: int | None = None

    @property
    def classes_(self) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._classes

    def _build_class_weights(self, y_encoded: np.ndarray, benign_weight_boost: float) -> torch.Tensor:
        classes, counts = np.unique(y_encoded, return_counts=True)
        total = len(y_encoded)
        n_classes = len(classes)
        weights = np.zeros(n_classes)
        for c, cnt in zip(classes, counts):
            weights[c] = total / (n_classes * cnt)
        for i, label in enumerate(self._classes):
            if str(label).upper() in ("BENIGN", "BENIGNTRAFFIC"):
                weights[i] *= benign_weight_boost
                break
        return torch.tensor(weights, dtype=torch.float32).to(self._device)

    def _val_loss(
        self,
        X_val_tensor: torch.Tensor,
        y_val_tensor: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> float:
        self._net.eval()
        total_loss = 0.0
        n = len(X_val_tensor)
        eval_criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
        with torch.no_grad():
            for start in range(0, n, _VAL_CHUNK):
                chunk_X = X_val_tensor[start : start + _VAL_CHUNK].to(self._device)
                chunk_y = y_val_tensor[start : start + _VAL_CHUNK].to(self._device)
                total_loss += eval_criterion(self._net(chunk_X), chunk_y).item()
        return total_loss / n

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        epochs: int = 100,
        patience: int = 15,
        batch_size: int = 1024,
        lr: float = 1e-3,
        lr_scheduler_patience: int = 5,
        lr_scheduler_factor: float = 0.5,
        grad_clip: float = 1.0,
        benign_weight_boost: float = 3.0,
        seed: int = 42,
    ) -> None:
        import mlflow
        torch.manual_seed(seed)
        y_encoded = self._label_encoder.fit_transform(y)
        self._classes = self._label_encoder.classes_
        self._input_dim = X.shape[1]
        self._output_dim = len(self._classes)

        self._net = _MLP(self._input_dim, self._hidden_sizes, self._output_dim, self._dropout).to(self._device)

        class_weights = self._build_class_weights(y_encoded, benign_weight_boost)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=lr_scheduler_factor,
            patience=lr_scheduler_patience,
            min_lr=1e-6,
        )

        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y_encoded, dtype=torch.long)
        train_ds = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        has_val = X_val is not None and y_val is not None
        if has_val:
            y_val_encoded = self._label_encoder.transform(y_val)
            X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)
            y_val_tensor = torch.tensor(y_val_encoded, dtype=torch.long)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(epochs):
            self._net.train()
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self._device)
                y_batch = y_batch.to(self._device)
                optimizer.zero_grad()
                loss = criterion(self._net(X_batch), y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), grad_clip)
                optimizer.step()
                epoch_loss += loss.item() * len(X_batch)

            epoch_loss /= len(train_ds)
            mlflow.log_metric("train_loss", epoch_loss, step=epoch)

            if has_val:
                val_loss = self._val_loss(X_val_tensor, y_val_tensor, class_weights)
                scheduler.step(val_loss)
                mlflow.log_metric("val_loss", val_loss, step=epoch)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self._net.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
            else:
                best_state = {k: v.cpu().clone() for k, v in self._net.state_dict().items()}

        if best_state is not None:
            self._net.load_state_dict({k: v.to(self._device) for k, v in best_state.items()})

        self._net.eval()
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=min(_TRAIN_F1_SAMPLE, len(X)), replace=False)
        X_sample = torch.tensor(X.iloc[idx].values, dtype=torch.float32).to(self._device)
        with torch.no_grad():
            preds_encoded = torch.argmax(self._net(X_sample), dim=1).cpu().numpy()
        y_pred_labels = self._label_encoder.inverse_transform(preds_encoded)
        train_f1 = f1_score(y.iloc[idx], y_pred_labels, average="macro", zero_division=0)
        mlflow.log_metric("train_macro_f1", train_f1)
        mlflow.log_param("mlp_hidden_sizes", str(self._hidden_sizes))
        mlflow.log_param("mlp_dropout", self._dropout)
        mlflow.log_param("mlp_lr", lr)
        mlflow.log_param("mlp_batch_size", batch_size)
        mlflow.log_param("mlp_benign_weight_boost", benign_weight_boost)
        mlflow.log_param("mlp_seed", seed)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("Model has not been fitted yet.")
        self._net.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(X), _PREDICT_CHUNK):
                chunk = torch.tensor(
                    X.iloc[start : start + _PREDICT_CHUNK].values, dtype=torch.float32
                ).to(self._device)
                chunks.append(torch.softmax(self._net(chunk), dim=1).cpu().numpy())
        return np.vstack(chunks)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._net is None:
            raise RuntimeError("Model has not been fitted yet.")
        torch.save(
            {
                "state_dict": self._net.state_dict(),
                "hidden_sizes": self._hidden_sizes,
                "dropout": self._dropout,
                "input_dim": self._input_dim,
                "output_dim": self._output_dim,
                "label_encoder": self._label_encoder,
                "classes": self._classes,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "MLPModel":
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        instance = cls.__new__(cls)
        instance._hidden_sizes = data["hidden_sizes"]
        instance._dropout = data["dropout"]
        instance._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        instance._label_encoder = data["label_encoder"]
        instance._classes = data["classes"]
        instance._input_dim = data["input_dim"]
        instance._output_dim = data["output_dim"]
        instance._net = _MLP(
            instance._input_dim,
            instance._hidden_sizes,
            instance._output_dim,
            instance._dropout,
        ).to(instance._device)
        instance._net.load_state_dict({k: v.to(instance._device) for k, v in data["state_dict"].items()})
        instance._net.eval()
        return instance
