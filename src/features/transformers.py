import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

_ENGINEERED_COLS: tuple[str, ...] = (
    "syn_ratio",
    "rst_ratio",
    "psh_ratio",
    "fin_ratio",
    "ack_ratio",
    "syn_without_ack",
    "size_cv",
    "size_range_ratio",
    "header_payload_ratio",
    "iat_nonzero",
    "iat_cv",
    "rate_iat_ratio",
    "flow_density",
    "udp_dominance",
    "dns_udp",
    "http_iat_ratio",
    "arp_dominance",
    "icmp_ratio",
    "syn_ack_asymmetry",
    "teardown_ratio",
    "flag_activity_ratio",
    "rst_fin_ratio",
    "payload_per_pkt",
    "psh_ack_to_flood_ratio",
    "encrypted_ratio",
)

_REQUIRED_COLS: frozenset[str] = frozenset({
    "Number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "fin_flag_number", "ack_flag_number", "AVG", "Std", "Max", "Min",
    "Tot size", "Header_Length", "IAT", "Variance", "Rate",
    "TCP", "UDP", "DNS", "HTTP", "HTTPS", "ARP", "ICMP",
    "syn_count", "ack_count", "fin_count", "rst_count",
})


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureEngineeringTransformer":
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        missing = _REQUIRED_COLS - set(X.columns)
        if missing:
            raise ValueError(f"Missing required columns for feature engineering: {sorted(missing)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")

        n1 = X["Number"] + 1
        avg1 = X["AVG"] + 1
        iat1 = X["IAT"] + 1
        proto1 = X["TCP"] + X["UDP"] + 1

        engineered = {
            "syn_ratio": X["syn_flag_number"] / n1,
            "rst_ratio": X["rst_flag_number"] / n1,
            "psh_ratio": X["psh_flag_number"] / n1,
            "fin_ratio": X["fin_flag_number"] / n1,
            "ack_ratio": X["ack_flag_number"] / n1,
            "syn_without_ack": X["syn_flag_number"] - X["ack_flag_number"],
            "size_cv": X["Std"] / avg1,
            "size_range_ratio": (X["Max"] - X["Min"]) / avg1,
            "header_payload_ratio": X["Header_Length"] / (X["Tot size"] + 1),
            "iat_nonzero": (X["IAT"] > 0).astype(np.float32),
            "iat_cv": X["Variance"] / (X["IAT"] ** 2 + 1),
            "rate_iat_ratio": X["Rate"] / iat1,
            "flow_density": X["Number"] / iat1,
            "udp_dominance": X["UDP"] / proto1,
            "dns_udp": X["DNS"] * X["UDP"],
            "http_iat_ratio": X["HTTP"] / iat1,
            "arp_dominance": X["ARP"] / (X["ARP"] + proto1),
            "icmp_ratio": X["ICMP"] / n1,
            "syn_ack_asymmetry": (X["syn_count"] - X["ack_count"]).abs(),
            "teardown_ratio": (X["fin_count"] + X["rst_count"]) / n1,
            "flag_activity_ratio": (
                X["syn_count"] + X["ack_count"] + X["fin_count"] + X["rst_count"]
            ) / n1,
            "rst_fin_ratio": (X["rst_flag_number"] + X["fin_flag_number"]) / n1,
            "payload_per_pkt": (X["AVG"] - X["Header_Length"]) / avg1,
            "psh_ack_to_flood_ratio": (X["psh_flag_number"] + X["ack_flag_number"]) / (X["syn_flag_number"] + X["rst_flag_number"] + 1),
            "encrypted_ratio": X["HTTPS"] / (X["HTTP"] + X["HTTPS"] + 1),
        }

        return pd.concat([X, pd.DataFrame(engineered, index=X.index)], axis=1)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if hasattr(self, "feature_names_in_"):
            original = list(self.feature_names_in_)
        elif input_features is not None:
            original = list(input_features)
        else:
            original = []
        return np.asarray(original + list(_ENGINEERED_COLS), dtype=object)


class ClipTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, lower: float = 1.0, upper: float = 99.0) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> "ClipTransformer":
        X = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanpercentile(X, self.lower, axis=0).astype(np.float32)
        self.upper_bounds_ = np.nanpercentile(X, self.upper, axis=0).astype(np.float32)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray, y=None) -> np.ndarray:
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_"])
        X = np.array(X, dtype=np.float32)
        np.clip(X, self.lower_bounds_, self.upper_bounds_, out=X)
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class LogTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> "LogTransformer":
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray, y=None) -> np.ndarray:
        X = np.array(X, dtype=np.float32)
        np.maximum(X, 0.0, out=X)
        np.log1p(X, out=X)
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
