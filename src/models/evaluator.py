import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from omegaconf import DictConfig
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


def _try_shap(model: BaseModel, X: pd.DataFrame, feature_names: list[str], output_dir: Path) -> None:
    try:
        import shap
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from xgboost import XGBClassifier

        background = X.sample(min(100, len(X)), random_state=42)
        inner = getattr(model, "_model", None)
        if inner is None:
            logger.info("SHAP skipped: %s uses '_net', not '_model'", type(model).__name__)
            return

        if isinstance(inner, (XGBClassifier, RandomForestClassifier)):
            explainer = shap.TreeExplainer(inner)
            shap_values = explainer.shap_values(background)
            shap_arr = np.abs(np.array(shap_values))
            if shap_arr.ndim == 3:
                shap_arr = shap_arr.mean(axis=-1)
            elif shap_arr.ndim == 4:
                shap_arr = shap_arr.mean(axis=(0, -1))
        elif isinstance(inner, LogisticRegression):
            explainer = shap.LinearExplainer(inner, background)
            shap_values = explainer.shap_values(background)
            shap_arr = np.abs(np.array(shap_values))
            if shap_arr.ndim == 3:
                shap_arr = shap_arr.mean(axis=0)
        else:
            logger.warning("SHAP skipped: no suitable explainer for %s", type(inner).__name__)
            return

        mean_shap = np.mean(shap_arr, axis=0).ravel()

        top20_idx = np.argsort(mean_shap)[-20:][::-1]
        top20_names = [feature_names[i] for i in top20_idx]
        top20_vals = mean_shap[top20_idx]

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(top20_names[::-1], top20_vals[::-1])
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Top-20 Feature Importances (SHAP)")
        plt.tight_layout()
        shap_path = output_dir / "shap_beeswarm.png"
        fig.savefig(shap_path)
        plt.close(fig)
        mlflow.log_artifact(str(shap_path))
    except Exception as exc:
        logger.warning("SHAP computation failed: %s", exc)


def _detect_benign_label(classes: np.ndarray) -> str:
    for candidate in ("BenignTraffic", "Benign", "benign", "BENIGN"):
        if candidate in classes:
            return candidate
    return str(classes[0])


def _tune_thresholds(
    proba: np.ndarray,
    y_true: pd.Series,
    classes: np.ndarray,
    fpr_budget: float,
) -> dict[str, float]:
    """
    Joint 2-parameter threshold search: find (benign_thresh, attack_thresh)
    that maximises macro-F1 subject to global FPR_benign <= fpr_budget.
    """
    benign_label = _detect_benign_label(classes)
    is_benign = (y_true == benign_label).to_numpy()
    n_benign = int(is_benign.sum())

    best_f1 = -1.0
    best_b = 0.5
    best_a = 0.5

    candidates = np.linspace(0.05, 0.90, 18)
    for b_thresh in candidates:
        for a_thresh in candidates:
            thresholds = {
                str(cls): (b_thresh if cls == benign_label else a_thresh)
                for cls in classes
            }
            y_pred = _apply_thresholds(proba, classes, thresholds)
            fp = int((is_benign & (y_pred != benign_label)).sum())
            fpr = fp / max(n_benign, 1)
            if fpr > fpr_budget:
                continue
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_b = b_thresh
                best_a = a_thresh

    return {
        str(cls): (best_b if cls == benign_label else best_a)
        for cls in classes
    }


def _apply_thresholds(
    proba: np.ndarray,
    classes: np.ndarray,
    thresholds: dict[str, float],
) -> np.ndarray:
    thresh_arr = np.array([thresholds.get(str(cls), 0.5) for cls in classes], dtype=np.float32)
    # Adjusted score: proba / threshold. A class "activates" when proba >= threshold (adj >= 1).
    adj = proba / np.where(thresh_arr > 0, thresh_arr, 1e-9)
    activated = proba >= thresh_arr
    masked = np.where(activated, adj, -np.inf)
    best_idx = np.argmax(masked, axis=1)
    # Fallback to standard argmax for rows where nothing activates
    all_suppressed = ~activated.any(axis=1)
    if all_suppressed.any():
        best_idx[all_suppressed] = np.argmax(proba[all_suppressed], axis=1)
    return classes[best_idx]


def evaluate(
    model: BaseModel,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    output_dir: Path,
    cfg: DictConfig,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fpr_budget = float(cfg.get("fpr_budget", 0.01))
    classes = model.classes_

    proba = model.predict_proba(X)
    y_pred = model.predict(X)

    macro_f1 = f1_score(y, y_pred, average="macro", zero_division=0)

    per_class_recall: dict[str, float] = {}
    for cls in classes:
        y_true_binary = (y == cls).astype(int)
        y_pred_binary = (y_pred == cls).astype(int)
        r = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        per_class_recall[str(cls)] = float(r)

    benign_label = _detect_benign_label(classes)
    is_benign_true = y == benign_label
    is_benign_pred = y_pred == benign_label
    fp_benign = int(((is_benign_true) & (~is_benign_pred)).sum())
    n_benign = int(is_benign_true.sum())
    fpr_benign = float(fp_benign / max(n_benign, 1))

    cm = confusion_matrix(y, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(max(8, len(classes)), max(6, len(classes))))
    sns.heatmap(
        cm,
        annot=len(classes) <= 20,
        fmt="d",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
        cmap="Blues",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path)
    plt.close(fig)
    mlflow.log_artifact(str(cm_path))

    tuned_thresholds = _tune_thresholds(proba, y, classes, fpr_budget)
    y_pred_tuned = _apply_thresholds(proba, classes, tuned_thresholds)

    tuned_macro_f1 = f1_score(y, y_pred_tuned, average="macro", zero_division=0)
    tuned_macro_precision = precision_score(y, y_pred_tuned, average="macro", zero_division=0)
    tuned_macro_recall = recall_score(y, y_pred_tuned, average="macro", zero_division=0)

    is_benign_pred_tuned = y_pred_tuned == benign_label
    fp_benign_tuned = int(((is_benign_true) & (~is_benign_pred_tuned)).sum())
    tuned_fpr_benign = float(fp_benign_tuned / max(n_benign, 1))

    _try_shap(model, X, feature_names, output_dir)

    mlflow.log_metric("macro_f1", macro_f1)
    mlflow.log_metric("fpr_benign", fpr_benign)
    mlflow.log_metric("tuned_macro_f1", tuned_macro_f1)
    mlflow.log_metric("tuned_macro_precision", tuned_macro_precision)
    mlflow.log_metric("tuned_macro_recall", tuned_macro_recall)
    mlflow.log_metric("tuned_fpr_benign", tuned_fpr_benign)
    for cls, r in per_class_recall.items():
        mlflow.log_metric(f"recall_{cls}", r)

    metrics = {
        "macro_f1": tuned_macro_f1,
        "macro_precision": tuned_macro_precision,
        "macro_recall": tuned_macro_recall,
        "per_class_recall": per_class_recall,
        "fpr_benign": tuned_fpr_benign,
        "confusion_matrix": cm.tolist(),
        "tuned_thresholds": tuned_thresholds,
        "argmax_macro_f1": macro_f1,
        "argmax_fpr_benign": fpr_benign,
    }
    return metrics
