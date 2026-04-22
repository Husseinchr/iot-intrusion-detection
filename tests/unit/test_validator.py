import numpy as np
import pandas as pd
import pandera.pandas
import pandera.errors
import pytest

from src.data.validator import FEATURE_COLUMNS, LABEL_COLUMN, VALID_LABELS, validate_raw

_VALID_LABEL = next(iter(VALID_LABELS))


@pytest.fixture()
def valid_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {feat: rng.random(10).astype(np.float64) for feat in FEATURE_COLUMNS}
    data[LABEL_COLUMN] = [_VALID_LABEL] * 5 + ["DDOS-ICMP_FLOOD"] * 5
    return pd.DataFrame(data)


@pytest.fixture()
def df_missing_column(valid_df: pd.DataFrame) -> pd.DataFrame:
    return valid_df.drop(columns=["Time_To_Live"])


@pytest.fixture()
def df_missing_igmp(valid_df: pd.DataFrame) -> pd.DataFrame:
    return valid_df.drop(columns=["IGMP"])


@pytest.fixture()
def df_null_feature(valid_df: pd.DataFrame) -> pd.DataFrame:
    df = valid_df.copy()
    df.loc[0, "Rate"] = np.nan
    return df


@pytest.fixture()
def df_null_label(valid_df: pd.DataFrame) -> pd.DataFrame:
    df = valid_df.copy()
    df.loc[0, LABEL_COLUMN] = None
    return df


@pytest.fixture()
def df_invalid_label(valid_df: pd.DataFrame) -> pd.DataFrame:
    df = valid_df.copy()
    df.loc[0, LABEL_COLUMN] = "NOT_A_VALID_CLASS"
    return df


def test_valid_dataframe_passes(valid_df: pd.DataFrame) -> None:
    validate_raw(valid_df)


def test_missing_time_to_live_raises(df_missing_column: pd.DataFrame) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        validate_raw(df_missing_column)


def test_missing_igmp_raises(df_missing_igmp: pd.DataFrame) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        validate_raw(df_missing_igmp)


def test_null_numeric_feature_raises(df_null_feature: pd.DataFrame) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        validate_raw(df_null_feature)


def test_null_label_raises(df_null_label: pd.DataFrame) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        validate_raw(df_null_label)


def test_invalid_label_raises(df_invalid_label: pd.DataFrame) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        validate_raw(df_invalid_label)


def test_feature_count_is_39(valid_df: pd.DataFrame) -> None:
    assert len(FEATURE_COLUMNS) == 39
