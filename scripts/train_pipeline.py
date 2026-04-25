import gc
import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.pipeline import Pipeline

warnings.filterwarnings(
    "ignore",
    message=".*l1_ratio.*|.*penalty.*deprecated.*|.*Inconsistent values.*",
    category=FutureWarning,
    module="sklearn",
)
warnings.filterwarnings(
    "ignore",
    message=".*l1_ratio.*|.*penalty.*deprecated.*|.*Inconsistent values.*",
    category=UserWarning,
    module="sklearn",
)

from src.data.label_mapper import map_labels, resolve_map
from src.data.loader import load_full, load_sampled
from src.features.leakage_check import audit_and_raise
from src.features.pipeline import build_pipeline, fit_pipeline, save_pipeline
from src.models.baseline import LogisticRegressionModel
from src.models.ensemble import RandomForestModel, XGBoostModel
from src.models.evaluator import evaluate
from src.models.neural import MLPModel

logger = logging.getLogger(__name__)


def _resample_minority(
    X: pd.DataFrame,
    y: pd.Series,
    min_samples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series]:
    from imblearn.over_sampling import SMOTE

    counts = y.value_counts()
    minority_classes = [cls for cls, cnt in counts.items() if cnt < min_samples]
    if not minority_classes:
        return X, y

    min_count = int(counts[minority_classes].min())
    k_neighbors = min(5, min_count - 1)
    if k_neighbors < 1:
        logger.warning("Skipping SMOTE: smallest minority class has only %d samples.", min_count)
        return X, y

    strategy = {cls: min_samples for cls in minority_classes}
    smote = SMOTE(sampling_strategy=strategy, random_state=seed, k_neighbors=k_neighbors)
    X_arr, y_arr = smote.fit_resample(X.values, y.values)

    n_synthetic = len(X_arr) - len(X)
    logger.info("SMOTE added %d synthetic samples for %d minority classes.", n_synthetic, len(minority_classes))
    mlflow.log_metric("smote_synthetic_samples", n_synthetic)

    return pd.DataFrame(X_arr, columns=X.columns), pd.Series(y_arr, name=y.name, dtype=y.dtype)


def _active_label_map(cfg: DictConfig) -> dict | None:
    name = cfg.get("label_map", None)
    if name is not None:
        return resolve_map(str(name))
    if cfg.get("family_labels", False):
        return resolve_map("family")
    return None


def _build_model(cfg: DictConfig):
    name = cfg.model.name
    if name == "lr":
        return LogisticRegressionModel(
            C=float(cfg.model.get("C", 0.1)),
            max_iter=int(cfg.model.get("max_iter", 3000)),
            solver=str(cfg.model.get("solver", "saga")),
            l1_ratio=float(cfg.model.get("l1_ratio", 1.0)),
            tol=float(cfg.model.get("tol", 1e-3)),
        )
    if name == "rf":
        return RandomForestModel(
            n_estimators=int(cfg.model.get("n_estimators", 150)),
            max_depth=cfg.model.get("max_depth", 20),
            min_samples_leaf=int(cfg.model.get("min_samples_leaf", 15)),
            max_features=cfg.model.get("max_features", "sqrt"),
            max_samples=float(cfg.model.max_samples) if cfg.model.get("max_samples") is not None else None,
            n_jobs=int(cfg.model.get("n_jobs", -1)),
        )
    if name == "xgb":
        return XGBoostModel(
            n_estimators=int(cfg.model.get("n_estimators", 400)),
            max_depth=int(cfg.model.get("max_depth", 7)),
            learning_rate=float(cfg.model.get("learning_rate", 0.05)),
            subsample=float(cfg.model.get("subsample", 0.8)),
            colsample_bytree=float(cfg.model.get("colsample_bytree", 0.5)),
            colsample_bylevel=float(cfg.model.get("colsample_bylevel", 0.7)),
            min_child_weight=int(cfg.model.get("min_child_weight", 10)),
            reg_alpha=float(cfg.model.get("reg_alpha", 0.05)),
            reg_lambda=float(cfg.model.get("reg_lambda", 1.0)),
            n_jobs=int(cfg.model.get("n_jobs", -1)),
        )
    if name == "mlp":
        return MLPModel(
            hidden_sizes=list(cfg.model.get("hidden_layers", [512, 256, 128, 64])),
            dropout=float(cfg.model.get("dropout", 0.15)),
        )
    raise ValueError(f"Unknown model name: {name}")


def _save_metadata(
    path: Path,
    model,
    pipeline: Pipeline,
    val_metrics: dict,
    cfg: DictConfig,
) -> None:
    classes = [str(c) for c in model.classes_]
    metadata = {
        "model_version": f"{cfg.model.name}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_type": type(model).__name__,
        "val_macro_f1": round(float(val_metrics.get("macro_f1", 0.0)), 6),
        "val_macro_precision": round(float(val_metrics.get("macro_precision", 0.0)), 6),
        "val_macro_recall": round(float(val_metrics.get("macro_recall", 0.0)), 6),
        "val_fpr_benign": round(float(val_metrics.get("fpr_benign", 0.0)), 6),
        "classes": classes,
        "class_count": len(classes),
        "feature_count": len(pipeline.get_feature_names_out()),
        "config": OmegaConf.to_container(cfg.model, resolve=True),
    }
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Model metadata saved to %s", path)


def _load_and_transform(
    path: Path,
    label_col: str,
    pipeline: Pipeline,
    feature_names: list[str],
    max_rows_per_class: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    if max_rows_per_class is not None:
        df = load_sampled(path, label_col, max_rows_per_class, seed)
    else:
        df = load_full(path)
    X = df.drop(columns=[label_col])
    y = df[label_col]
    del df
    X_t = pd.DataFrame(
        pipeline.transform(X), columns=feature_names, dtype=np.float32
    )
    del X
    return X_t, y


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    splits_dir = Path(cfg.splits_dir)
    label_col = cfg.label_column
    seed = int(cfg.seed)
    active_map = _active_label_map(cfg)
    max_rows_train = cfg.model.get("max_rows_per_class", cfg.get("max_rows_per_class", None))
    max_rows_val = cfg.model.get("max_rows_per_class_val", cfg.get("max_rows_per_class_val", None))

    # ── 1. Load + transform train (sampled to avoid OOM) ──────────────────────
    train_path = splits_dir / "train.parquet"
    if max_rows_train is not None:
        train_raw = load_sampled(train_path, label_col, int(max_rows_train), seed)
    else:
        train_raw = load_full(train_path)

    X_train_raw = train_raw.drop(columns=[label_col]).astype(np.float32)
    y_train = train_raw[label_col].copy()
    del train_raw
    gc.collect()

    audit_and_raise(X_train_raw, y_train, threshold=float(cfg.leakage_threshold))

    if active_map is not None:
        y_train = map_labels(y_train, active_map)

    pipeline = build_pipeline(cfg)
    fit_pipeline(pipeline, X_train_raw)

    pipeline_path = Path(cfg.artifact_dir) / "pipeline.pkl"
    save_pipeline(pipeline, pipeline_path)

    feature_names = list(pipeline.get_feature_names_out())
    X_train_t = pd.DataFrame(
        pipeline.transform(X_train_raw), columns=feature_names, dtype=np.float32
    )
    del X_train_raw
    gc.collect()

    min_smote = cfg.model.get("min_smote_samples", cfg.get("min_smote_samples", None))
    if min_smote is not None:
        X_train_t, y_train = _resample_minority(X_train_t, y_train, int(min_smote), seed)

    # ── 2. Load val once — reused for early stopping and evaluation ───────────
    X_val_t, y_val = _load_and_transform(
        splits_dir / "val.parquet", label_col, pipeline, feature_names, max_rows_val, seed,
    )
    if active_map is not None:
        y_val = map_labels(y_val, active_map)

    # ── 3. Build + fit model ───────────────────────────────────────────────────
    model = _build_model(cfg)
    output_dir = Path(cfg.artifact_dir) / cfg.model.name
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow.end_run()
    with mlflow.start_run():
        mlflow.log_param("model_class", type(model).__name__)
        mlflow.log_param("label_map", cfg.get("label_map", "family" if cfg.get("family_labels", False) else "none"))
        mlflow.log_params(OmegaConf.to_container(cfg.model, resolve=True))

        if cfg.model.name == "mlp":
            model.fit(
                X_train_t,
                y_train,
                X_val=X_val_t,
                y_val=y_val,
                epochs=int(cfg.model.get("epochs", 100)),
                patience=int(cfg.model.get("patience", 15)),
                batch_size=int(cfg.model.get("batch_size", 1024)),
                lr=float(cfg.model.get("lr", 1e-3)),
                lr_scheduler_patience=int(cfg.model.get("lr_scheduler_patience", 10)),
                lr_scheduler_factor=float(cfg.model.get("lr_scheduler_factor", 0.5)),
                grad_clip=float(cfg.model.get("grad_clip", 1.0)),
                benign_weight_boost=float(cfg.model.get("benign_weight_boost", 3.0)),
                seed=int(cfg.seed),
            )
        elif cfg.model.name == "xgb":
            early_stopping_rounds = cfg.model.get("early_stopping_rounds", None)
            if early_stopping_rounds is not None:
                model.fit(
                    X_train_t, y_train,
                    X_val=X_val_t, y_val=y_val,
                    early_stopping_rounds=int(early_stopping_rounds),
                )
            else:
                model.fit(X_train_t, y_train)
        else:
            model.fit(X_train_t, y_train)

        del X_train_t, y_train
        gc.collect()

        # ── 4. Evaluate val ────────────────────────────────────────────────────
        val_metrics = evaluate(model, X_val_t, y_val, feature_names, output_dir / "val", cfg)
        del X_val_t, y_val
        gc.collect()

        mlflow.log_metric("val_macro_f1", val_metrics["macro_f1"])
        mlflow.log_metric("val_fpr_benign", val_metrics["fpr_benign"])

        # ── 5. Evaluate test ───────────────────────────────────────────────────
        X_test_t, y_test = _load_and_transform(
            splits_dir / "test.parquet", label_col, pipeline, feature_names,
            max_rows_val, seed,
        )
        if active_map is not None:
            y_test = map_labels(y_test, active_map)
        evaluate(model, X_test_t, y_test, feature_names, output_dir / "test", cfg)
        del X_test_t, y_test
        gc.collect()

    model_path = output_dir / "model.pkl"
    model.save(model_path)
    _save_metadata(output_dir / "metadata.json", model, pipeline, val_metrics, cfg)

    logger.info("Training complete. Artifact: %s", model_path)


if __name__ == "__main__":
    main()
