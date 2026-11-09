from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK = 400
PRED_LEN = 120
FEATURE_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


def load_kline_data(
    csv_path: str | Path,
    lookback: int = LOOKBACK,
    pred_len: int = PRED_LEN,
) -> pd.DataFrame:
    """Load and validate K-line data for a lookback/prediction window."""
    df = pd.read_csv(csv_path)

    required_columns = ["timestamps", *FEATURE_COLUMNS]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    df["timestamps"] = pd.to_datetime(df["timestamps"], errors="raise")

    missing_values = df.isna().sum()
    columns_with_missing_values = missing_values[missing_values > 0].to_dict()
    if columns_with_missing_values:
        raise ValueError(f"CSV contains missing values: {columns_with_missing_values}")

    timestamps = df["timestamps"]
    if len(timestamps) < 2:
        raise ValueError("At least two timestamps are required to validate continuity.")
    if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be strictly increasing with no duplicates.")

    intervals = timestamps.diff().iloc[1:]
    if not intervals.eq(intervals.iloc[0]).all():
        raise ValueError("Timestamps must be continuous at a consistent interval.")

    required_rows = lookback + pred_len
    if len(df) < required_rows:
        raise ValueError(
            f"CSV has {len(df)} rows; at least {required_rows} are required "
            f"for lookback={lookback} and pred_len={pred_len}."
        )

    return df


def validate_prediction_output(
    pred_df: pd.DataFrame,
    y_timestamp: pd.Series,
) -> None:
    """Validate forecast values and ensure rows match the requested future timestamps."""
    expected_index = pd.DatetimeIndex(pd.to_datetime(y_timestamp))
    if not pred_df.index.equals(expected_index):
        raise ValueError("Prediction index does not match the requested future timestamps.")

    missing_columns = [column for column in FEATURE_COLUMNS if column not in pred_df.columns]
    if missing_columns:
        raise ValueError(f"Prediction is missing required columns: {missing_columns}")

    try:
        prices = pred_df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Prediction columns must contain numeric values.") from exc

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Prediction columns must contain only finite numeric values.")
    if prices["close"].nunique() < 2:
        raise ValueError("Predicted close prices are flat.")
