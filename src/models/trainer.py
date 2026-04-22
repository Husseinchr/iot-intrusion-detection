from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.models.base import BaseModel


def cross_validate_model(
    model_cls: type[BaseModel],
    X: pd.DataFrame,
    y: pd.Series,
    cfg: DictConfig,
    n_splits: int = 5,
) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=False)
    fold_f1s = []

    model_kwargs = dict(cfg.get("model_kwargs", {}))
    fit_kwargs = dict(cfg.get("fit", {}))

    for train_idx, val_idx in skf.split(X, y):
        X_fold_train = X.iloc[train_idx].reset_index(drop=True)
        y_fold_train = y.iloc[train_idx].reset_index(drop=True)
        X_fold_val = X.iloc[val_idx].reset_index(drop=True)
        y_fold_val = y.iloc[val_idx].reset_index(drop=True)

        model = model_cls(**model_kwargs)
        model.fit(X_fold_train, y_fold_train, **fit_kwargs)

        y_pred = model.predict(X_fold_val)
        f1 = f1_score(y_fold_val, y_pred, average="macro", zero_division=0)
        fold_f1s.append(f1)

    fold_f1s_arr = np.array(fold_f1s)
    return {
        "macro_f1_mean": float(np.mean(fold_f1s_arr)),
        "macro_f1_std": float(np.std(fold_f1s_arr)),
        "fold_macro_f1s": fold_f1s,
    }
