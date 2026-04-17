"""Feature engineering for predictive maintenance pipeline."""

import pandas as pd
import numpy as np
from ..data.loader import INFORMATIVE_SENSORS


def add_rolling_features(
    df: pd.DataFrame,
    sensors: list[str] = None,
    windows: list[int] = None,
) -> pd.DataFrame:
    """Add rolling statistics for each sensor.
    
    Computes rolling mean and standard deviation over specified windows,
    grouped by engine_id to prevent data leakage across engines.
    """
    sensors = sensors or INFORMATIVE_SENSORS
    windows = windows or [5, 10, 20]
    df = df.copy()

    for sensor in sensors:
        for w in windows:
            grouped = df.groupby("engine_id")[sensor]
            df[f"{sensor}_roll_mean_{w}"] = grouped.transform(
                lambda x: x.rolling(window=w, min_periods=1).mean()
            )
            df[f"{sensor}_roll_std_{w}"] = grouped.transform(
                lambda x: x.rolling(window=w, min_periods=1).std().fillna(0)
            )

    return df


def add_trend_features(
    df: pd.DataFrame,
    sensors: list[str] = None,
    window: int = 10,
) -> pd.DataFrame:
    """Add linear trend (slope) features for each sensor.
    
    Captures the direction and rate of sensor degradation over recent history.
    """
    sensors = sensors or INFORMATIVE_SENSORS
    df = df.copy()

    def rolling_slope(series, w):
        """Compute slope of linear fit over rolling window."""
        def _slope(x):
            if len(x) < 2:
                return 0.0
            t = np.arange(len(x))
            try:
                coeffs = np.polyfit(t, x, 1)
                return coeffs[0]
            except (np.linalg.LinAlgError, ValueError):
                return 0.0
        return series.rolling(window=w, min_periods=2).apply(_slope, raw=True)

    for sensor in sensors:
        df[f"{sensor}_trend"] = df.groupby("engine_id")[sensor].transform(
            lambda x: rolling_slope(x, window)
        )

    return df


def add_cycle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cycle-based features."""
    df = df.copy()

    # Normalized cycle position within each engine's observed history
    df["cycle_norm"] = df.groupby("engine_id")["cycle"].transform(
        lambda x: (x - x.min()) / max(x.max() - x.min(), 1)
    )

    # Log cycle
    df["cycle_log"] = np.log1p(df["cycle"])

    return df


def add_sensor_diff_features(
    df: pd.DataFrame,
    sensors: list[str] = None,
) -> pd.DataFrame:
    """Add first-difference features (cycle-over-cycle change) for sensors."""
    sensors = sensors or INFORMATIVE_SENSORS
    df = df.copy()

    for sensor in sensors:
        df[f"{sensor}_diff"] = df.groupby("engine_id")[sensor].diff().fillna(0)

    return df


def engineer_features(
    df: pd.DataFrame,
    include_rolling: bool = True,
    include_trends: bool = True,
    include_diffs: bool = True,
    rolling_windows: list[int] = None,
    trend_window: int = 10,
) -> pd.DataFrame:
    """Run the full feature engineering pipeline.
    
    Args:
        df: Raw training or test DataFrame
        include_rolling: Add rolling statistics
        include_trends: Add degradation trend features
        include_diffs: Add first-difference features
        rolling_windows: Window sizes for rolling stats
        trend_window: Window for trend computation
    
    Returns:
        DataFrame with all engineered features
    """
    df = add_cycle_features(df)

    if include_rolling:
        df = add_rolling_features(df, windows=rolling_windows)

    if include_trends:
        df = add_trend_features(df, window=trend_window)

    if include_diffs:
        df = add_sensor_diff_features(df)

    # Fill any remaining NaN from rolling operations
    df = df.fillna(0)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get list of feature columns (excluding id, cycle, and target)."""
    exclude = {"engine_id", "cycle", "rul", "max_cycle"}
    return [c for c in df.columns if c not in exclude]


def prepare_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul: pd.Series,
) -> tuple:
    """Prepare final train/test splits with engineered features.
    
    For test data, we only predict on the last cycle of each engine.
    
    Returns:
        (X_train, y_train, X_test, y_test, feature_names)
    """
    feature_cols = get_feature_columns(train_df)

    X_train = train_df[feature_cols].values
    y_train = train_df["rul"].values

    # Test: take the last cycle per engine
    test_last = test_df.groupby("engine_id").last().reset_index()
    X_test = test_last[feature_cols].values
    y_test = test_rul.values

    return X_train, y_train, X_test, y_test, feature_cols
