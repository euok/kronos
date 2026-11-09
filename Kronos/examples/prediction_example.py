import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Kronos, KronosTokenizer, KronosPredictor
from kline_data import (
    FEATURE_COLUMNS,
    LOOKBACK,
    PRED_LEN,
    load_kline_data,
    validate_prediction_output,
)
from trading_signals import generate_kline_signal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "XSHG_5min_600977.csv"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "predictions"


def plot_prediction(kline_df, pred_df, output_path):
    historical_df = kline_df.set_index("timestamps")
    sr_close = historical_df['close']
    sr_pred_close = pred_df['close']
    sr_close.name = 'Ground Truth'
    sr_pred_close.name = "Prediction"

    sr_volume = historical_df['volume']
    sr_pred_volume = pred_df['volume']
    sr_volume.name = 'Ground Truth'
    sr_pred_volume.name = "Prediction"

    close_df = pd.concat([sr_close, sr_pred_close], axis=1)
    volume_df = pd.concat([sr_volume, sr_pred_volume], axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(close_df['Ground Truth'], label='Ground Truth', color='blue', linewidth=1.5)
    ax1.plot(close_df['Prediction'], label='Prediction', color='red', linewidth=1.5)
    ax1.set_ylabel('Close Price', fontsize=14)
    ax1.legend(loc='lower left', fontsize=12)
    ax1.grid(True)

    ax2.plot(volume_df['Ground Truth'], label='Ground Truth', color='blue', linewidth=1.5)
    ax2.plot(volume_df['Prediction'], label='Prediction', color='red', linewidth=1.5)
    ax2.set_ylabel('Volume', fontsize=14)
    ax2.legend(loc='upper left', fontsize=12)
    ax2.grid(True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# 1. Load Model and Tokenizer
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# 2. Instantiate Predictor
predictor = KronosPredictor(model, tokenizer, max_context=512)

# 3. Prepare Data
lookback = LOOKBACK
pred_len = PRED_LEN
df = load_kline_data(DATA_PATH, lookback, pred_len)

x_df = df.iloc[:lookback][FEATURE_COLUMNS]
x_timestamp = df.iloc[:lookback]["timestamps"]
y_timestamp = df.iloc[lookback:lookback + pred_len]["timestamps"]

# 4. Make Prediction
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)
validate_prediction_output(pred_df, y_timestamp)
signal = generate_kline_signal(
    pred_df,
    last_historical_close=x_df["close"].iloc[-1],
    min_alpha=0.01,
    risk_budget=0.01,
    max_position=1.0,
    transaction_cost_bps=5.0,
    slippage_bps=5.0,
)

# 5. Visualize Results
print("Forecasted Data Head:")
print(pred_df.head())
print("Forecast signal and risk sizing:")
print(signal)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
forecast_path = RESULTS_DIR / "XSHG_5min_600977_forecast.csv"
plot_path = RESULTS_DIR / "XSHG_5min_600977_forecast.png"
pred_df.to_csv(forecast_path, index_label="timestamps")
print(f"Saved forecast data to {forecast_path}")

# Combine historical and forecasted data for plotting
kline_df = df.loc[:lookback+pred_len-1]

# visualize
plot_prediction(kline_df, pred_df, plot_path)
print(f"Saved forecast plot to {plot_path}")
