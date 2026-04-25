import logging
import threading
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import stats

logger = logging.getLogger(__name__)


class DriftDetector:

    def __init__(self, reference_df: pd.DataFrame, cfg: DictConfig) -> None:
        self._reference_df = reference_df
        self._cfg = cfg

    def detect(self, current_df: pd.DataFrame) -> dict:
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.report import Report
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=self._reference_df, current_data=current_df)
        result = report.as_dict()

        drift_results = result["metrics"][0]["result"]
        drift_detected: bool = drift_results["dataset_drift"]
        share_drifted: float = drift_results["share_of_drifted_columns"]
        drifted_columns: list[str] = [
            col
            for col, col_result in drift_results["drift_by_columns"].items()
            if col_result["drift_detected"]
        ]

        return {
            "drift_detected": drift_detected,
            "share_of_drifted_columns": share_drifted,
            "drifted_columns": drifted_columns,
        }

    def generate_report(self, current_df: pd.DataFrame, output_path: Path) -> None:
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.report import Report
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=self._reference_df, current_data=current_df)
        report.save_html(str(output_path))


class StreamingDriftMonitor:

    def __init__(
        self,
        reference_features: np.ndarray,
        reference_predictions: np.ndarray,
        feature_names: list[str],
        key_features: list[str],
        window_size: int = 10_000,
        ks_alpha: float = 0.01,
        alert_rate_threshold: float = 0.3,
    ) -> None:
        self._reference_features = reference_features
        self._ref_class_dist = self._class_distribution(reference_predictions)
        self._all_classes = np.unique(reference_predictions)
        self._feature_names = feature_names
        self._key_feature_indices: list[int] = [
            feature_names.index(f) for f in key_features if f in feature_names
        ]
        self._key_feature_names = [
            f for f in key_features if f in feature_names
        ]
        self._window_size = window_size
        self._ks_alpha = ks_alpha
        self._alert_rate_threshold = alert_rate_threshold

        self._feature_buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self._pred_buffer: deque[str] = deque(maxlen=window_size)
        self._lock = threading.Lock()

    @staticmethod
    def _class_distribution(predictions: np.ndarray) -> dict:
        unique, counts = np.unique(predictions, return_counts=True)
        total = len(predictions)
        return {str(u): cnt / total for u, cnt in zip(unique, counts)}

    def update(self, feature_vector: np.ndarray, prediction: str) -> None:
        with self._lock:
            self._feature_buffer.append(feature_vector)
            self._pred_buffer.append(prediction)

    def _ks_feature_drift(self) -> dict[str, dict]:
        results: dict[str, dict] = {}
        current_arr = np.array(self._feature_buffer)
        for idx, name in zip(self._key_feature_indices, self._key_feature_names):
            ref_col = self._reference_features[:, idx]
            cur_col = current_arr[:, idx]
            stat, p_value = stats.ks_2samp(ref_col, cur_col)
            drifted = bool(p_value < self._ks_alpha)
            if drifted:
                results[name] = {"type": "feature_distribution", "p_value": float(p_value), "ks_stat": float(stat)}
        return results

    def _chi2_class_drift(self) -> dict | None:
        current_preds = np.array(list(self._pred_buffer))
        current_dist = self._class_distribution(current_preds)
        all_classes = sorted(set(self._ref_class_dist) | set(current_dist))
        ref_freqs = np.array([self._ref_class_dist.get(c, 1e-10) for c in all_classes])
        cur_freqs = np.array([current_dist.get(c, 1e-10) for c in all_classes])
        cur_observed = cur_freqs * len(current_preds)
        ref_expected = ref_freqs * len(current_preds)
        stat, p_value = stats.chisquare(cur_observed, ref_expected)
        if p_value < self._ks_alpha:
            return {"type": "class_mix", "p_value": float(p_value), "chi2_stat": float(stat)}
        return None

    def _alert_rate_spike(self) -> dict | None:
        preds = list(self._pred_buffer)
        benign_variants = {"BenignTraffic", "Benign", "benign", "BENIGN"}
        alert_rate = sum(1 for p in preds if p not in benign_variants) / len(preds)
        if alert_rate > self._alert_rate_threshold:
            return {"type": "alert_spike", "current_rate": float(alert_rate), "threshold": self._alert_rate_threshold}
        return None

    def check(self) -> dict:
        with self._lock:
            n = len(self._feature_buffer)

        if n < self._window_size:
            return {"drift_detected": False, "buffer_fill": n, "buffer_size": self._window_size, "details": {}}

        with self._lock:
            details: dict[str, dict] = {}
            details.update(self._ks_feature_drift())
            class_result = self._chi2_class_drift()
            if class_result is not None:
                details["class_distribution"] = class_result
            rate_result = self._alert_rate_spike()
            if rate_result is not None:
                details["alert_rate"] = rate_result

        return {
            "drift_detected": len(details) > 0,
            "buffer_fill": n,
            "buffer_size": self._window_size,
            "details": details,
        }

    def metrics_for_alert_engine(self) -> dict:
        report = self.check()
        return {
            "drift_detected": float(report["drift_detected"]),
            "share_of_drifted_features": len(report["details"]) / max(len(self._key_feature_names), 1),
        }
