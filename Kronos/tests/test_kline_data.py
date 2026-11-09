import pandas as pd
import pytest

from examples.kline_data import (
    FEATURE_COLUMNS,
    LOOKBACK,
    PRED_LEN,
    load_kline_data,
    validate_prediction_output,
)
from examples.trading_signals import generate_kline_signal


def make_kline_data(rows=LOOKBACK + PRED_LEN):
    return pd.DataFrame(
        {
            "timestamps": pd.date_range("2024-01-01", periods=rows, freq="5min"),
            **{column: range(rows) for column in FEATURE_COLUMNS},
        }
    )


def test_load_kline_data_converts_timestamps_and_checks_required_columns(tmp_path):
    csv_path = tmp_path / "kline.csv"
    make_kline_data().to_csv(csv_path, index=False)

    df = load_kline_data(csv_path)

    assert pd.api.types.is_datetime64_any_dtype(df["timestamps"])
    assert set(FEATURE_COLUMNS).issubset(df.columns)
    assert len(df) >= LOOKBACK + PRED_LEN


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.drop(columns="amount"), "missing required columns"),
        (lambda df: df.assign(close=df["close"].mask(df.index == 2)), "missing values"),
        (
            lambda df: df.assign(
                timestamps=df["timestamps"].mask(df.index == 2, df["timestamps"].iloc[1])
            ),
            "strictly increasing",
        ),
        (
            lambda df: df.assign(
                timestamps=df["timestamps"].mask(
                    df.index == 2, df["timestamps"].iloc[2] + pd.Timedelta(minutes=1)
                )
            ),
            "continuous",
        ),
    ],
)
def test_load_kline_data_rejects_invalid_input(tmp_path, mutate, message):
    csv_path = tmp_path / "invalid.csv"
    mutate(make_kline_data()).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match=message):
        load_kline_data(csv_path)


def test_load_kline_data_requires_full_prediction_window(tmp_path):
    csv_path = tmp_path / "short.csv"
    make_kline_data(rows=LOOKBACK + PRED_LEN - 1).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="at least 520 are required"):
        load_kline_data(csv_path)


def test_validate_prediction_output_accepts_numeric_non_flat_future_projection():
    timestamps = pd.date_range("2024-01-03", periods=PRED_LEN, freq="5min")
    pred_df = pd.DataFrame(
        {column: range(PRED_LEN) for column in FEATURE_COLUMNS},
        index=timestamps,
    )

    validate_prediction_output(pred_df, pd.Series(timestamps))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.assign(close=1), "flat"),
        (lambda df: df.assign(close="not-a-price"), "numeric"),
        (lambda df: df.assign(close=float("inf")), "finite"),
        (lambda df: df.set_axis(pd.date_range("2024-01-04", periods=PRED_LEN, freq="5min")), "index"),
    ],
)
def test_validate_prediction_output_rejects_invalid_projection(mutate, message):
    timestamps = pd.date_range("2024-01-03", periods=PRED_LEN, freq="5min")
    pred_df = pd.DataFrame(
        {column: range(PRED_LEN) for column in FEATURE_COLUMNS},
        index=timestamps,
    )

    with pytest.raises(ValueError, match=message):
        validate_prediction_output(mutate(pred_df), pd.Series(timestamps))


def test_generate_kline_signal_scales_long_position_and_deducts_round_trip_costs():
    pred_df = pd.DataFrame({"close": [101.0, 102.0, 103.0, 104.0]})

    result = generate_kline_signal(
        pred_df,
        last_historical_close=100.0,
        min_alpha=0.01,
        risk_budget=0.02,
        max_position=0.5,
        transaction_cost_bps=5.0,
        slippage_bps=5.0,
    )

    assert result["expected_return"] == pytest.approx(0.04)
    assert result["total_round_trip_cost"] == pytest.approx(0.002)
    assert result["net_expected_return"] == pytest.approx(0.038)
    assert result["signal"] == 1
    assert 0 < result["position_size"] <= 0.5
    assert result["signed_position"] == result["position_size"]


def test_generate_kline_signal_blocks_trade_below_net_alpha_threshold():
    pred_df = pd.DataFrame({"close": [100.1, 100.2, 100.3, 100.4]})

    result = generate_kline_signal(
        pred_df,
        last_historical_close=100.0,
        min_alpha=0.01,
        transaction_cost_bps=5.0,
        slippage_bps=5.0,
    )

    assert result["signal"] == 0
    assert result["position_size"] == 0
    assert result["reason"] == "net_alpha_below_threshold"


def test_generate_kline_signal_supports_short_direction():
    pred_df = pd.DataFrame({"close": [99.0, 98.0, 97.0, 96.0]})

    result = generate_kline_signal(
        pred_df,
        last_historical_close=100.0,
        min_alpha=0.01,
        transaction_cost_bps=1.0,
        slippage_bps=1.0,
    )

    assert result["signal"] == -1
    assert result["signed_position"] < 0
    assert abs(result["net_expected_return"]) < abs(result["expected_return"])
