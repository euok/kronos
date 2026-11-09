import numpy as np
import pandas as pd


def generate_kline_signal(
    pred_df: pd.DataFrame,
    last_historical_close: float,
    *,
    min_alpha: float = 0.01,
    risk_budget: float = 0.01,
    max_position: float = 1.0,
    transaction_cost_bps: float = 5.0,
    slippage_bps: float = 5.0,
) -> dict[str, float | int | str]:
    """Generate a thresholded forecast signal with volatility-scaled sizing.

    Volatility is estimated from the forecast close-to-close returns, including
    the return from the last historical close to the first forecast close, and
    scaled to the forecast horizon using a square-root-of-time assumption.
    Costs and slippage are specified per side and charged for a round trip.
    """
    if "close" not in pred_df.columns:
        raise ValueError("Prediction is missing the required 'close' column.")
    if len(pred_df) < 3:
        raise ValueError("At least three forecast closes are required to estimate volatility.")

    numeric_close = pd.to_numeric(pred_df["close"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(numeric_close).all() or (numeric_close <= 0).any():
        raise ValueError("Forecast close prices must be finite and greater than zero.")

    try:
        historical_close = float(last_historical_close)
    except (TypeError, ValueError) as exc:
        raise ValueError("Last historical close must be a finite positive number.") from exc
    if not np.isfinite(historical_close) or historical_close <= 0:
        raise ValueError("Last historical close must be a finite positive number.")

    parameters = {
        "min_alpha": min_alpha,
        "risk_budget": risk_budget,
        "max_position": max_position,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
    }
    for name, value in parameters.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")
    if max_position == 0:
        raise ValueError("max_position must be greater than zero.")

    expected_return = float(numeric_close[-1] / historical_close - 1.0)
    forecast_path = np.concatenate(([historical_close], numeric_close))
    forecast_returns = np.diff(forecast_path) / forecast_path[:-1]
    predicted_volatility = float(
        np.std(forecast_returns, ddof=1) * np.sqrt(len(forecast_returns))
    )
    direction = int(np.sign(expected_return))

    transaction_cost = 2 * transaction_cost_bps / 10_000
    slippage_cost = 2 * slippage_bps / 10_000
    total_cost = transaction_cost + slippage_cost
    net_expected_return = float(expected_return - direction * total_cost)

    if predicted_volatility == 0:
        signal = 0
        position_size = 0.0
        reason = "zero_predicted_volatility"
    elif abs(net_expected_return) < min_alpha or direction == 0:
        signal = 0
        position_size = 0.0
        reason = "net_alpha_below_threshold"
    else:
        signal = int(np.sign(net_expected_return))
        position_size = min(max_position, risk_budget / predicted_volatility)
        reason = "trade"

    return {
        "expected_return": expected_return,
        "predicted_volatility": predicted_volatility,
        "transaction_cost": transaction_cost,
        "slippage_cost": slippage_cost,
        "total_round_trip_cost": total_cost,
        "net_expected_return": net_expected_return,
        "signal": signal,
        "position_size": float(position_size),
        "signed_position": float(signal * position_size),
        "reason": reason,
    }
