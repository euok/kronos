from pathlib import Path

import numpy as np
import pandas as pd


ROW_COUNT = 550
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "XSHG_5min_600977.csv"


def generate_synthetic_kline_data() -> pd.DataFrame:
    """Create reproducible synthetic five-minute OHLCV data."""
    rng = np.random.default_rng(seed=2025)
    timestamps = pd.date_range(
        start="2025-01-01",
        periods=ROW_COUNT,
        freq="5min",
    )

    open_prices = np.empty(ROW_COUNT)
    close_prices = np.empty(ROW_COUNT)
    open_prices[0] = 100.0
    close_prices[:] = open_prices[0] * np.exp(
        np.cumsum(rng.normal(loc=0.00005, scale=0.0015, size=ROW_COUNT))
    )
    open_prices[1:] = close_prices[:-1]

    candle_highs = np.maximum(open_prices, close_prices)
    candle_lows = np.minimum(open_prices, close_prices)
    high_prices = candle_highs * (1 + rng.uniform(0.0001, 0.001, ROW_COUNT))
    low_prices = candle_lows * (1 - rng.uniform(0.0001, 0.001, ROW_COUNT))
    volumes = rng.lognormal(mean=10.0, sigma=0.35, size=ROW_COUNT).round()
    amounts = volumes * (open_prices + close_prices) / 2

    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": open_prices,
            "high": high_prices,
            "low": low_prices,
            "close": close_prices,
            "volume": volumes,
            "amount": amounts,
        }
    )


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_kline_data()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} synthetic K-line rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
