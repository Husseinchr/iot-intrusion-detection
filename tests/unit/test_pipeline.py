import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from sklearn.pipeline import Pipeline

from src.features.pipeline import build_pipeline, fit_pipeline
from src.features.transformers import (
    ClipTransformer,
    FeatureEngineeringTransformer,
    LogTransformer,
    _ENGINEERED_COLS,
)

RAW_FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
    "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
]

SKEWED_FEATURES = [
    "Rate", "IAT", "Number", "Tot size", "Tot sum",
    "ack_count", "syn_count", "fin_count", "rst_count", "Variance", "Header_Length",
    "syn_ack_asymmetry", "dns_udp", "iat_cv", "rate_iat_ratio", "flow_density",
]

ALL_FEATURES = RAW_FEATURES + list(_ENGINEERED_COLS)
TOTAL_FEATURES = len(ALL_FEATURES)


@pytest.fixture()
def cfg():
    return OmegaConf.create({
        "numeric": ALL_FEATURES,
        "skewed": SKEWED_FEATURES,
        "clip_lower_pct": 1.0,
        "clip_upper_pct": 99.0,
        "leakage_threshold": 0.95,
    })


@pytest.fixture()
def train_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {feat: rng.exponential(scale=10.0, size=200) for feat in RAW_FEATURES}
    )


@pytest.fixture()
def test_df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {feat: rng.exponential(scale=10.0, size=50) for feat in RAW_FEATURES}
    )


def test_build_pipeline_returns_pipeline(cfg) -> None:
    pipeline = build_pipeline(cfg)
    assert isinstance(pipeline, Pipeline)
    assert "engineer" in pipeline.named_steps
    assert "transform" in pipeline.named_steps


def test_feature_engineering_adds_correct_columns(train_df: pd.DataFrame) -> None:
    transformer = FeatureEngineeringTransformer()
    transformer.fit(train_df)
    out = transformer.transform(train_df)
    assert set(_ENGINEERED_COLS).issubset(set(out.columns))
    assert out.shape[0] == len(train_df)
    assert out.shape[1] == len(RAW_FEATURES) + len(_ENGINEERED_COLS)


def test_feature_engineering_no_nans_or_inf(train_df: pd.DataFrame) -> None:
    transformer = FeatureEngineeringTransformer()
    transformer.fit(train_df)
    out = transformer.transform(train_df)
    engineered_cols = list(_ENGINEERED_COLS)
    assert not out[engineered_cols].isnull().any().any()
    assert not np.isinf(out[engineered_cols].values).any()


def test_feature_engineering_zero_number_safe() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {feat: rng.exponential(scale=10.0, size=50) for feat in RAW_FEATURES}
    )
    df["Number"] = 0.0
    df["IAT"] = 0.0
    transformer = FeatureEngineeringTransformer()
    transformer.fit(df)
    out = transformer.transform(df)
    assert not np.isinf(out[list(_ENGINEERED_COLS)].values).any()


def test_fit_pipeline_correct_shape(cfg, train_df: pd.DataFrame) -> None:
    pipeline = build_pipeline(cfg)
    fit_pipeline(pipeline, train_df)
    X_out = pipeline.transform(train_df)
    assert X_out.shape[0] == len(train_df)
    assert X_out.shape[1] == TOTAL_FEATURES


def test_pipeline_train_test_same_columns(
    cfg, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    pipeline = build_pipeline(cfg)
    fit_pipeline(pipeline, train_df)
    assert pipeline.transform(train_df).shape[1] == pipeline.transform(test_df).shape[1]


def test_skewed_features_go_through_log(cfg, train_df: pd.DataFrame) -> None:
    pipeline = build_pipeline(cfg)
    fit_pipeline(pipeline, train_df)
    ct = pipeline.named_steps["transform"]
    transformers = {name: t for name, t, _ in ct.transformers_}
    assert "skewed" in transformers
    skewed_pipe = transformers["skewed"]
    assert any(isinstance(step, LogTransformer) for _, step in skewed_pipe.steps)


def test_all_features_preserved_after_transform(cfg, train_df: pd.DataFrame) -> None:
    pipeline = build_pipeline(cfg)
    fit_pipeline(pipeline, train_df)
    X_out = pipeline.transform(train_df)
    assert X_out.shape[1] == TOTAL_FEATURES


def test_clip_transformer_vectorized() -> None:
    transformer = ClipTransformer(lower=1.0, upper=99.0)
    rng = np.random.default_rng(42)
    X = rng.uniform(-100, 200, size=(500, 5))
    transformer.fit(X)
    result = transformer.transform(X)
    assert result.shape == X.shape
    assert np.all(result >= transformer.lower_bounds_)
    assert np.all(result <= transformer.upper_bounds_)


def test_log_transformer_applies_log1p() -> None:
    transformer = LogTransformer()
    X = np.array([[0.0, 1.0, 9.0]])
    transformer.fit(X)
    result = transformer.transform(X)
    np.testing.assert_allclose(result, np.log1p(X))


def test_pipeline_deterministic(cfg, train_df: pd.DataFrame) -> None:
    p1 = build_pipeline(cfg)
    fit_pipeline(p1, train_df)
    p2 = build_pipeline(cfg)
    fit_pipeline(p2, train_df)
    np.testing.assert_allclose(p1.transform(train_df), p2.transform(train_df))
