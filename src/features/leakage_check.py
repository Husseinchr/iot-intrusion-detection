import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif

_MAX_LEAKAGE_ROWS = 50_000


def check_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.95,
) -> list[str]:
    mask = X.notna().all(axis=1)
    X_clean = X.loc[mask]
    y_clean = y.loc[mask]

    if len(X_clean) > _MAX_LEAKAGE_ROWS:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_clean), size=_MAX_LEAKAGE_ROWS, replace=False)
        X_clean = X_clean.iloc[idx]
        y_clean = y_clean.iloc[idx]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_clean)

    mi_scores = mutual_info_classif(X_clean, y_encoded, discrete_features=False, random_state=42)

    max_possible = np.log(len(np.unique(y_encoded)))
    if max_possible == 0:
        return []

    normalized_scores = mi_scores / max_possible

    flagged = [
        col
        for col, score in zip(X_clean.columns, normalized_scores)
        if score >= threshold
    ]

    return flagged


def audit_and_raise(
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.95,
) -> None:
    flagged = check_leakage(X, y, threshold)
    if flagged:
        raise ValueError(
            f"Potential data leakage detected in features (threshold={threshold}): {flagged}"
        )
