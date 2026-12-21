<div align="center">
  <h2><b>Kronos: A Foundation Model for the Language of Financial Markets </b></h2>
</div>


<div align="center">

</a> 
<a href="https://huggingface.co/NeoQuasar"> 
<img src="https://img.shields.io/badge/🤗-Hugging_Face-yellow" alt="Hugging Face"> 
</a> 
<a href="https://shiyu-coder.github.io/Kronos-demo/"> <img src="https://img.shields.io/badge/🚀-Live_Demo-brightgreen" alt="Live Demo"> </a>
<a href="https://github.com/shiyu-coder/Kronos/graphs/commit-activity"> 
<img src="https://img.shields.io/github/last-commit/shiyu-coder/Kronos?color=blue" alt="Last Commit"> 
</a> 
<a href="https://github.com/shiyu-coder/Kronos/stargazers"> 
<img src="https://img.shields.io/github/stars/shiyu-coder/Kronos?color=lightblue" alt="GitHub Stars"> 
</a> 
<a href="https://github.com/shiyu-coder/Kronos/network/members"> 
<img src="https://img.shields.io/github/forks/shiyu-coder/Kronos?color=yellow" alt="GitHub Forks"> 
</a> 
<a href="./LICENSE"> 
<img src="https://img.shields.io/github/license/shiyu-coder/Kronos?color=green" alt="License"> 
</a>

</div>

<div align="center">
  <!-- Keep these links. Translations will automatically update with the README. -->
  <a href="https://zdoc.app/de/shiyu-coder/Kronos">Deutsch</a> | 
  <a href="https://zdoc.app/es/shiyu-coder/Kronos">Español</a> | 
  <a href="https://zdoc.app/fr/shiyu-coder/Kronos">Français</a> | 
  <a href="https://zdoc.app/ja/shiyu-coder/Kronos">日本語</a> | 
  <a href="https://zdoc.app/ko/shiyu-coder/Kronos">한국어</a> | 
  <a href="https://zdoc.app/pt/shiyu-coder/Kronos">Português</a> | 
  <a href="https://zdoc.app/ru/shiyu-coder/Kronos">Русский</a> | 
  <a href="https://zdoc.app/zh/shiyu-coder/Kronos">中文</a>
</div>

<p align="center">

<img src="./figures/logo.png" width="100">

</p>

> Kronos is the **first open-source foundation model** for financial candlesticks (K-lines), 
> trained on data from over **45 global exchanges**.


</div>

## Repository Quick Start

This checkout combines the Kronos forecasting model with research, historical
replay, paper-risk, and operator-console tooling. The console is PAPER/REPLAY
only; it does not expose live broker order routes.

### Architecture

- `model/` and `finetune_csv/` contain the forecasting model and fine-tuning
  tools.
- `services/` contains forecasting, signal, risk, OMS, audit, and replay
  components.
- `run_replay.py` and `run_paper_soak.py` provide bounded historical replay
  and paper-soak entry points.
- `console/api/` is the FastAPI operations API; `console/ui/` is its React,
  TypeScript, and Vite frontend. See [`console/README.md`](console/README.md)
  for the console security model and detailed setup.
- `webui/` is a retired Flask UI retained only for compatibility tests.

### Local setup and fast tests

Use Python 3.11+ for the console and tests. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The fast suite also includes compatibility tests for the retired Flask module.
Install its dependencies only when running those tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r webui\requirements.txt
.\.venv\Scripts\python.exe -m pytest -q -m "not slow and not network"
```

The `slow` and `network` markers identify tests excluded from the default CI
slice. The console UI requires Node.js 22+:

```powershell
Set-Location console\ui
npm ci
npm test
npm run lint
npm run build
```

The build script runs `tsc -b` followed by the Vite production build.

### Console, replay, and paper-soak commands

Set local-only console credentials in PowerShell, then start the loopback API:

```powershell
$env:KRONOS_CONSOLE_AUTH_TOKEN = (& .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))")
$env:KRONOS_RISK_HMAC_KEY = (& .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))")
$env:KRONOS_CONSOLE_UI_ORIGIN = "http://127.0.0.1:5173"
.\.venv\Scripts\python.exe -m console.api
```

In another terminal, run the frontend from `console\ui` with
`npm run dev -- --host 127.0.0.1`. For a replay, provide a compatible OHLCV
CSV; `--max-bars` bounds the input. Replay now requires state-dict SHA-256 pins
for both loaded components; provide the hashes verified for the checkpoints:

```powershell
.\.venv\Scripts\python.exe run_replay.py `
  --data .\data\historical_prices.csv --max-bars 500 `
  --model-sha256 $env:KRONOS_MODEL_SHA256 `
  --tokenizer-sha256 $env:KRONOS_TOKENIZER_SHA256
```

For Binance USDs-M futures research targeting `XAUUSDT`, use
`tools\fetch_binance_klines.py`. It fetches chunked `/fapi/v1/klines` candles
and aligned 8-hour `/fapi/v1/fundingRate` history, normalizes `openTime` to UTC
start timestamps, checks gaps/duplicates/outliers, and writes Parquet plus
SHA-256 manifests and QA JSON. The default public host is
`https://fapi.binance.com`; `--base-url` may select a configured demo host:

```powershell
.\.venv\Scripts\python.exe tools\fetch_binance_klines.py --output-dir .\data\binance --interval 1m
```

Use `--fixture <binance-response.json>` to exercise the parser and writers fully
offline. Pytest never invokes Binance network endpoints. The `research` package contains shared-exit baselines,
purged/embargoed walk-forward folds, and performance/cost-stress/shock reports;
the report functions consume supplied historical shock windows and do not
fabricate market data.

A local mock-broker historical soak can be bounded with:

```powershell
.\.venv\Scripts\python.exe run_paper_soak.py --cycle-mode historical --broker mock --data .\data\historical_prices.csv --max-cycles 3 --allow-ephemeral-key
```

Use `--help` on either runner for the available controls. The mock-broker
example requires no external credentials.

### Docker Compose

Create a local `.env` with independent secrets (never commit it), validate the
configuration, and start the stack:

```powershell
$token = (& .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))")
$hmac = (& .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))")
@"
KRONOS_CONSOLE_AUTH_TOKEN=$token
KRONOS_RISK_HMAC_KEY=$hmac
"@ | Set-Content -Encoding ascii .env
docker compose config --quiet
docker compose up --build
```

The UI is served at `http://127.0.0.1:8080` and the API at
`http://127.0.0.1:8000`. Stop with `docker compose down`; avoid `down -v` if
you need to preserve the named run and audit volumes.

---

## 📰 News
*   🚩 **[2025.11.10]** Kronos has been accpeted by AAAI 2026.
*   🚩 **[2025.08.17]** We have released the scripts for fine-tuning! Check them out to adapt Kronos to your own tasks.
*   🚩 **[2025.08.02]** Our paper is now available on [arXiv](https://arxiv.org/abs/2508.02739)!

<p align="center">

## 📜 Introduction

**Kronos** is a family of decoder-only foundation models, pre-trained specifically for the "language" of financial markets—K-line sequences. Unlike general-purpose TSFMs, Kronos is designed to handle the unique, high-noise characteristics of financial data. It leverages a novel two-stage framework: 
1. A specialized tokenizer first quantizes continuous, multi-dimensional K-line data (OHLCV) into **hierarchical discrete tokens**. 
2. A large, autoregressive Transformer is then pre-trained on these tokens, enabling it to serve as a unified model for diverse quantitative tasks.

<p align="center">
    <img src="figures/overview.png" alt="" align="center" width="700px" />
</p>

## ✨ Live Demo 
We have set up a live demo to visualize Kronos's forecasting results. The webpage showcases a forecast for the **BTC/USDT** trading pair over the next 24 hours. 

**👉 [Access the Live Demo Here](https://shiyu-coder.github.io/Kronos-demo/)** 

## 📦 Model Zoo 
We release a family of pre-trained models with varying capacities to suit different computational and application needs. All models are readily accessible from the Hugging Face Hub.

| Model        | Tokenizer                                                                       | Context length | Params  | Open-source                                                               |
|--------------|---------------------------------------------------------------------------------| -------------- | ------ |---------------------------------------------------------------------------|
| Kronos-mini  | [Kronos-Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k)     | 2048           | 4.1M   | ✅ [NeoQuasar/Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini)  |
| Kronos-small | [Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512            | 24.7M  | ✅ [NeoQuasar/Kronos-small](https://huggingface.co/NeoQuasar/Kronos-small) |
| Kronos-base  | [Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512            | 102.3M | ✅ [NeoQuasar/Kronos-base](https://huggingface.co/NeoQuasar/Kronos-base)   |
| Kronos-large | [Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 512            | 499.2M | ❌                                                                         |


## 🚀 Getting Started

### Installation

1. Install Python 3.10+, and then install the dependencies:

```shell
pip install -r requirements.txt
```

### 📈 Making Forecasts

Forecasting with Kronos is straightforward using the `KronosPredictor` class. It handles data preprocessing, normalization, prediction, and inverse normalization, allowing you to get from raw data to forecasts in just a few lines of code.

**Important Note**: The `max_context` for `Kronos-small` and `Kronos-base` is **512**. This is the maximum sequence length the model can process. For optimal performance, it is recommended that your input data length (i.e., `lookback`) does not exceed this limit. The `KronosPredictor` will automatically handle truncation for longer contexts.

Here is a step-by-step guide to making your first forecast.

#### 1. Load the Tokenizer and Model

First, load a pre-trained Kronos model and its corresponding tokenizer from the Hugging Face Hub.

```python
from model import Kronos, KronosTokenizer, KronosPredictor

# Load from Hugging Face Hub
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
```

#### 2. Instantiate the Predictor

Create an instance of `KronosPredictor`, passing the model, tokenizer, and desired device.

```python
# Initialize the predictor
predictor = KronosPredictor(model, tokenizer, max_context=512)
```

#### 3. Prepare Input Data

The `predict` method requires three main inputs:
-   `df`: A pandas DataFrame containing the historical K-line data. It must include columns `['open', 'high', 'low', 'close']`. `volume` and `amount` are optional.
-   `x_timestamp`: A pandas Series of timestamps corresponding to the historical data in `df`.
-   `y_timestamp`: A pandas Series of timestamps for the future periods you want to predict.

```python
import pandas as pd

# Load your data
df = pd.read_csv("./data/XSHG_5min_600977.csv")
df['timestamps'] = pd.to_datetime(df['timestamps'])

# Define context window and prediction length
lookback = 400
pred_len = 120

# Prepare inputs for the predictor
x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df.loc[:lookback-1, 'timestamps']
y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']
```

#### 4. Generate Forecasts 

Call the `predict` method to generate forecasts. You can control the sampling process with parameters like `T`, `top_p`, and `sample_count` for probabilistic forecasting.

```python
# Generate predictions
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,          # Temperature for sampling
    top_p=0.9,      # Nucleus sampling probability
    sample_count=1  # Number of forecast paths to generate and average
)

print("Forecasted Data Head:")
print(pred_df.head())
```

The `predict` method returns a pandas DataFrame containing the forecasted values for `open`, `high`, `low`, `close`, `volume`, and `amount`, indexed by the `y_timestamp` you provided.

For efficient processing of multiple time series, Kronos provides a `predict_batch` method that enables parallel prediction on multiple datasets simultaneously. This is particularly useful when you need to forecast multiple assets or time periods at once.

```python
# Prepare multiple datasets for batch prediction
df_list = [df1, df2, df3]  # List of DataFrames
x_timestamp_list = [x_ts1, x_ts2, x_ts3]  # List of historical timestamps
y_timestamp_list = [y_ts1, y_ts2, y_ts3]  # List of future timestamps

# Generate batch predictions
pred_df_list = predictor.predict_batch(
    df_list=df_list,
    x_timestamp_list=x_timestamp_list,
    y_timestamp_list=y_timestamp_list,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)

# pred_df_list contains prediction results in the same order as input
for i, pred_df in enumerate(pred_df_list):
    print(f"Predictions for series {i}:")
    print(pred_df.head())
```

**Important Requirements for Batch Prediction:**
- All series must have the same historical length (lookback window)
- All series must have the same prediction length (`pred_len`)
- Each DataFrame must contain the required columns: `['open', 'high', 'low', 'close']`
- `volume` and `amount` columns are optional and will be filled with zeros if missing

The `predict_batch` method leverages GPU parallelism for efficient processing and automatically handles normalization and denormalization for each series independently.

#### 5. Example and Visualization

For a complete, runnable script that includes data loading, prediction, and plotting, please see [`examples/prediction_example.py`](examples/prediction_example.py).

Running this script will generate a plot comparing the ground truth data against the model's forecast, similar to the one shown below:

<p align="center">
    <img src="figures/prediction_example.png" alt="Forecast Example" align="center" width="600px" />
</p>

Additionally, we provide a script that makes predictions without Volume and Amount data, which can be found in [`examples/prediction_wo_vol_example.py`](examples/prediction_wo_vol_example.py).

#### Multi-path forecaster service

`services/forecaster_service.py` wraps the model and tokenizer for independent stochastic paths (30 by default), per-horizon cumulative-return quantiles, directional and stop/target probabilities, and path dispersion. Stop-loss/target levels are configurable fractions from the last observed close; if both barriers fall inside the same candle, the service conservatively counts the stop first. A rolling conformal calibrator can widen quantile intervals from historical residuals, while the health monitor records empirical coverage and directional hit rates after outcomes are observed.

```python
from services.forecaster_service import KronosForecaster

forecaster = KronosForecaster(model, tokenizer, device="cuda:0", max_context=512)
forecast = forecaster.forecast(
    bars_df=x_df,
    x_ts=x_timestamp,
    y_ts=y_timestamp,
    pred_len=pred_len,
    stop_loss_pct=0.02,
    profit_target_pct=0.04,
)
print(forecast["model_fingerprint"], forecast["summary"])
# Once the future closes are known:
# forecaster.record_outcome(forecast, actual_close)
```

Each result includes independently sampled OHLC path DataFrames and a SHA-256 fingerprint over both model and tokenizer weights.

#### Macro and trigger agents

`services/agents/macro_agent.py` accepts an injected event extractor, validates its JSON-shaped result, and automatically schedules UTC blackout windows around configured high-impact releases. Its filtered regime engine computes normalized Bandt-Pompe permutation entropy from lagged close returns and maintains variance-ordered `CALM`, `ELEVATED`, and `STRESSED` labels with consecutive-bar hysteresis. `services/agents/trigger_agent.py` provides deterministic swing, order-block, liquidity-sweep, and fair-value-gap detectors, then gates a `TradeProposal` on forecast direction, matching structure, macro blackout status, normal spread, and forecast edge.

The trigger calibrates stop risk from historical bar volatility scaled by `sqrt(pred_len)`, capped by local swing structure and rounded to the instrument tick. Approval requires forecast alpha to strictly exceed round-trip spread, estimated slippage, round-trip fees, and the configured uncertainty multiple of forecast standard deviation. Supply these cost inputs in the forecast's price units and validate them for the target venue before use.

```python
from services.agents import MacroAgent, evaluate_trade_setup

macro_agent = MacroAgent(your_event_extractor)
macro = macro_agent.ingest(
    [{"text": news_text, "timestamp": release_timestamp}],
    now=current_utc_time,
)[0]
decision = evaluate_trade_setup(
    forecast,
    macro,
    recent_ohlc_bars,
    spread=spread_cost,
    commission=commission_cost,
    slippage=slippage_cost,
    market_spread_normal=True,
    max_spread=spread_limit,
)
if decision.approved:
    proposal = decision.proposal
```

The macro module does not generate trade proposals, and the extractor/market data integrations are supplied by the calling application. These structure rules are deterministic heuristics, not execution or investment advice.

Replay uses `services/execution/exit_supervisor.py` to process completed OHLC bars without future-bar look-ahead: it can take a partial profit at +1R, move the stop to break-even plus estimated fees, trail after +1.5R, and close at the configured maximum holding horizon. Generated exits are LIMIT orders with a protective price collar; replay records each exit reason and models fills at the adverse collar boundary. This remains a simplified simulation and is not a venue execution guarantee.

#### Deterministic risk gate and OMS

`services/risk/risk_gate.py` applies deterministic position sizing and configurable daily-loss, drawdown-tier, position-count, order-rate, price-collar, blackout, historical VaR, and expected-shortfall checks. Historical portfolio VaR/ES are calculated at the configured confidence from `RiskContext.portfolio_returns`; the candidate's full stop-loss exposure is added conservatively to both measures. Configure `RiskLimits` for the venue and portfolio before use.

The risk gate requires an application-managed secret of at least 32 bytes. Keep it outside source control and use a managed secret store in deployed systems. Each passing decision returns an HMAC-signed, expiring `RiskApproval`; the OMS validates the signature and expiry before every submission. The signature includes inward-rounded `collar_min_price` and `collar_max_price`, so downstream child limits cannot widen the approved price range.

`RiskGate` defaults to the T+0 registry in `services/instruments.py` (`XAU/USD`, `EUR/USD`, and `BTC/USDT`). These starter specifications are simulation-only and must be checked against the selected venue's contract, tick, lot, settlement, and USD-notional rules before any live use. Register a custom T+0 replay symbol by constructing an `InstrumentSpec` and passing the result of `register_replay_instrument(spec, existing_registry)` as `instrument_specs` to `RiskGate`; the helper rejects T+1 instruments. The gate rejects unregistered symbols, non-T+0 specifications, off-tick prices, below-minimum/above-maximum quantities, and notional-limit breaches. Prices are rounded conservatively (buy up, sell down), and quantities are floored to lot steps. `RiskGate.limits` and its instrument registry are read-only; `limits_digest` hashes the active risk limits and complete specification table and is included in each A6 replay startup event.

```python
from services.execution import MockBroker, OrderManagementSystem
from services.instruments import InstrumentSpec, register_replay_instrument
from services.risk import RiskContext, RiskGate, RiskLimits

registry = register_replay_instrument(
    InstrumentSpec(
        symbol="SYMBOL",
        asset_class="FX",
        tick_size=0.00001,
        lot_step=1000,
        min_lot=1000,
        max_lot=1_000_000,
        max_notional_usd=500_000,
    )
)
gate = RiskGate(
    secret_key,
    limits=RiskLimits(),
    instrument_specs=registry,
)
decision = gate.evaluate(
    proposal,
    portfolio_context,  # RiskContext with current equity, controls and returns
    decision_id=decision_id,
    symbol="SYMBOL",
    risk_pct=0.0025,
    contract_value=contract_value,
    max_slippage=max_slippage,
)
if decision.approved:
    oms = OrderManagementSystem(gate, MockBroker())
    order = oms.submit(decision.approval)
```

Position size is based on `equity * effective_risk_pct / (stop_distance * contract_value * contract_multiplier)`, where stop distance is measured from the signed, tick-quantized entry limit to the stop. This prevents a wide entry zone from being sized using a closer, lower-risk price than the one the OMS may actually submit. Quantity is then floored to the instrument's lot step; the gate rejects the result if it falls below minimum lot, exceeds maximum lot, or breaches maximum USD notional. `effective_risk_pct` applies the configured drawdown-tier multiplier. The policy digest is deterministic for the active immutable limits and instrument table. The mock adapter attaches stop and target levels to its broker-side order record, supports fills and reconciliation, and can be used without a live broker. Replace it with a `BrokerAdapter` implementation for a venue that confirms server-side protective orders. The broker adapter must persist and return the `decision_id` (for example as a broker client-order ID), allowing OMS reconciliation to restore tracked orders after a process restart. The OMS starts periodic reconciliation by default; call `shutdown()` during orderly application teardown. Its global kill switch is latched and blocks later submissions. Orders with state `UNKNOWN` are counted at their full approved quantity in worst-case exposure and keep reconciliation halted until broker truth resolves them.

`services/execution/execution_slicer.py` creates reproducible child-order plans with lot-step sizing jitter and a three-level passive-to-collared limit ladder. Every child price stays inside the signed approval collar. `ConductSurveillanceGuard` enforces a minimum resting lifetime and a configurable cancel-to-fill ratio; `OrderManagementSystem.cancel_order()` consults it before contacting an adapter. `services/execution/watchdog.py` runs an independent daemon heartbeat monitor and, when live positions or active orders exist, invokes the OMS kill switch and records an A6 alert on timeout.

`services/execution/brokers.py` contains standard-library HTTP adapters for OANDA practice (`OANDA_PRACTICE_TOKEN`, `OANDA_ACCOUNT_ID`) and Binance Spot testnet (`BINANCE_TESTNET_API_KEY`, `BINANCE_TESTNET_SECRET`). OANDA supports protected EUR/USD and XAU/USD limit orders; Binance submits a BTC/USDT OTOCO limit entry with attached stop/target legs and supports long spot exposure. Both adapters reject their live hostnames unless constructed with the explicit `allow_live=True` override. The Binance adapter is long-only and the adapters require venue-specific validation; they are sandbox integrations, not production certification. HTTP timeouts and submission-side 5xx responses become `UNKNOWN`, trigger OMS reconciliation, and retain full-size worst-case exposure until a venue sync resolves the state.

#### Post-trade audit and historical replay

`services/audit/audit_service.py` stores immutable, append-only component events with canonical JSON payloads, stage latency, and a SHA-256 hash chain. It records forecasts, macro assessments, trigger decisions, signed A4 approvals/vetoes, OMS states/fills, execution slippage, implementation-shortfall TCA, and replay outcomes. When a file path is supplied, records are fsynced as JSON Lines and the existing hash chain is verified when reopened.

`services/replay/replay_runner.py` steps through a CSV, DataFrame, or directory of CSV files, passing only each historical lookback to the forecaster and using the next `pred_len` bars as the replay horizon. It requires `MockBroker` and will not run against a live broker. Supply the production forecaster, macro agent, risk gate, OMS, and audit service; A3 defaults to `evaluate_trade_setup`. It records the delay, execution, fee, and opportunity-cost components of Implementation Shortfall, along with available 1/3/6-bar post-fill markouts, in A6 `tca_recorded` events and `ReplayResult.tca_metrics`. OMS reconciliation is checked before each evaluation, and a latched reconciliation fault blocks risk-increasing decisions. Metrics are based on realized mock fills and the stateful, collared exit supervisor, and should be treated as replay diagnostics rather than live-performance guarantees.

`services/tca.py` also provides a standalone `SlippageCalibrator`. It only accepts realized TCA records, gates updates on `min_samples`, bounds each update by `max_step_bps`, and supports rollback snapshots. It has no connection to risk limits or kill-switch thresholds; calibrated values require an explicit, separately reviewed integration before they can affect execution policy.

#### Continuous paper-soak supervision

`python run_paper_soak.py --max-cycles 3` starts a bounded monitor loop; `--max-cycles 0` runs until interrupted. The supervisor reconciles the OMS before each strategy cycle, pulses its independent dead-man watchdog, checks `logs/KILL_SWITCH.flag`, verifies the A6 chain, and atomically publishes `logs/paper_soak_state.json`. `--broker` supports `mock`, OANDA practice, and Binance testnet, with their corresponding credentials required for the remote sandbox adapters. `--symbols` must match both the approved T+0 registry and the selected broker.

No live market-data feed or alpha strategy is configured by default. `--cycle-mode monitor` remains the default and deliberately creates no entries. `--cycle-mode historical` selects deterministic historical/mock bars from `data/historical_prices.csv` (or a seeded synthetic stream) and reports market/regime telemetry without submitting orders. `--cycle-mode live` opts into the built-in closed-candle strategy provider; for example, `python run_paper_soak.py --cycle-mode live --broker mock --market-feed oanda_practice --symbols EUR/USD --timeframe 1m --lookback 400`. OANDA practice candles require `OANDA_PRACTICE_TOKEN`; Binance testnet candles use the public testnet klines endpoint and require `--symbols BTC/USDT`. Live mode also loads the configured Kronos model/tokenizer and requires the normal risk secret. It deduplicates closed bars, reports stale/gapped/feed-error states without treating them as entry signals, and runs the forecast, macro/regime, trigger, risk, OMS, exit, and TCA stages on fresh bars. Cost assumptions are configurable using `--spread-bps`, `--slippage-bps`, `--max-spread-bps`, `--max-slippage-bps`, and `--commission-per-unit`; the feeds provide candles rather than executable bid/ask quotes, so operators must validate these assumptions for their venue. Provider exit P&L/TCA is explicitly an estimate where the broker adapter does not return an exit fill price; the supervisor reconciles the resulting broker position and fails closed if a flatten leaves residual exposure.

Existing `--cycle-provider module:factory` plug-ins remain supported in the default monitor mode. A provider factory receives `oms`, `risk_gate`, `audit_service`, and `symbols`, and returns a cycle function which receives `cycle`, `exit_supervisor`, and `tca_tracker`. Market bars, forecast metadata, and feed status are included in soak state and A6 cycle records. The former Flask operations dashboard is deprecated and its launcher is disabled; use the authenticated PAPER/REPLAY console documented in [`console/README.md`](console/README.md). The Flask module is retained temporarily for compatibility tests only.

The project-root [`run_replay.py`](run_replay.py) wires these services to the pretrained Kronos-small model and defaults to `data/historical_prices.csv`, a 400-bar lookback, 120-bar horizon, 30 forecast paths, and a 1 bps spread estimate. If the CSV is absent, it writes a reproducible 2,000-bar synthetic OHLCV sample. Run `python run_replay.py --data data/historical_prices.csv --symbol XAU/USD --seed 42`; the symbol must be present in the approved T+0 registry, and unknown symbols fail startup rather than silently producing a replay with no eligible orders. The sample price data is synthetic and is not representative of XAU/USD or a venue. `KRONOS_RISK_HMAC_KEY` is required and must contain at least 32 bytes; replay startup fails if it is missing or too short. Replay records the seed, model/tokenizer identifiers, and active `limits_digest` in its A6 startup audit event. The default maximum market-data/heartbeat age is 86,400 seconds; override it with `--max-data-age-seconds`. The replay runner uses its simulated event time as heartbeat, so this check does not establish a live-feed heartbeat. The default commission is an illustrative USD 0.005 per unit and can be changed with `--commission-per-unit`; tune it for the instrument. The script uses an empty macro-event feed unless one is supplied in code, so it does not represent scheduled release blackouts by default. The script still requires model weights to be cached locally or downloadable from Hugging Face.


## 🔧 Finetuning on Your Own Data (A-Share Market Example)

We provide a complete pipeline for finetuning Kronos on your own datasets. As an example, we demonstrate how to use [Qlib](https://github.com/microsoft/qlib) to prepare data from the Chinese A-share market and conduct a simple backtest.

> **Disclaimer:** This pipeline is intended as a demonstration to illustrate the finetuning process. It is a simplified example and not a production-ready quantitative trading system. A robust quantitative strategy requires more sophisticated techniques, such as portfolio optimization and risk factor neutralization, to achieve stable alpha.

The finetuning process is divided into four main steps:

1.  **Configuration**: Set up paths and hyperparameters.
2.  **Data Preparation**: Process and split your data using Qlib.
3.  **Model Finetuning**: Finetune the Tokenizer and the Predictor models.
4.  **Backtesting**: Evaluate the finetuned model's performance.

### Prerequisites

1.  First, ensure you have all dependencies from `requirements.txt` installed.
2.  This pipeline relies on `qlib`. Please install it:
    ```shell
      pip install pyqlib
    ```
3.  You will need to prepare your Qlib data. Follow the [official Qlib guide](https://github.com/microsoft/qlib) to download and set up your data locally. The example scripts assume you are using daily frequency data.

    With `pyqlib` installed, the default China daily dataset can be downloaded with:
    ```shell
    python -c "from qlib.tests.data import GetData; GetData().qlib_data(target_dir='~/.qlib/qlib_data/cn_data', interval='1d', region='cn')"
    ```
    The Qlib bundle currently ends on **2020-09-25**. The default fine-tuning and backtest date ranges are set to this historical data; use a newer compatible Qlib dataset and update those ranges for more recent experiments.

### Step 1: Configure Your Experiment

All settings for data, training, and model paths are centralized in `finetune/config.py`. The default Qlib data location is `~/.qlib/qlib_data/cn_data`; adjust `qlib_data_path` if you downloaded data elsewhere.

*   `dataset_path`: Directory where the processed train/validation/test pickle files will be saved.
*   `save_path`: Base directory for saving model checkpoints.
*   `backtest_result_path`: Directory for saving backtesting results.
*   `pretrained_tokenizer_path` and `pretrained_predictor_path`: By default, these use the downloaded Kronos-Tokenizer-base and Kronos-small models in `~/.cache/kronos/models`; change them to use other local models.

You can also adjust other parameters like `instrument`, `train_time_range`, `epochs`, and `batch_size` to fit your specific task. If you don't use [Comet.ml](https://www.comet.com/), set `use_comet = False`.

The demo backtest uses the `mean` and `min` forecast aggregations by default. Transaction costs and slippage are configured with `backtest_open_cost`, `backtest_close_cost`, `backtest_min_cost`, and `backtest_impact_cost` in `finetune/config.py`; the default impact-cost/slippage rate is 5 bps.

### Step 2: Prepare the Dataset

Run the data preprocessing script. This script will load raw market data from your Qlib directory, process it, split it into training, validation, and test sets, and save them as pickle files.

```shell
python finetune/qlib_data_preprocess.py
```

After running, you will find `train_data.pkl`, `val_data.pkl`, and `test_data.pkl` in the directory specified by `dataset_path` in your config.

### Step 3: Run the Finetuning

The finetuning process consists of two stages: finetuning the tokenizer and then the predictor. Both training scripts require CUDA-enabled NVIDIA GPUs and use NCCL distributed training; use a compatible Linux/CUDA environment for training. The Web UI and data preprocessing can run on CPU.

#### 3.1 Finetune the Tokenizer

This step adjusts the tokenizer to the data distribution of your specific domain.

```shell
# Replace NUM_GPUS with the number of GPUs you want to use (e.g., 2)
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
```

The best tokenizer checkpoint will be saved to the path configured in `config.py` (derived from `save_path` and `tokenizer_save_folder_name`).

#### 3.2 Finetune the Predictor

This step finetunes the main Kronos model for the forecasting task.

```shell
# Replace NUM_GPUS with the number of GPUs you want to use (e.g., 2)
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
```

The best predictor checkpoint will be saved to the path configured in `config.py`.

### Step 4: Evaluate with Backtesting

Finally, run the backtesting script to evaluate your finetuned model. This script loads the models, performs inference on the test set, generates prediction signals (e.g., forecasted price change), and runs a simple top-K strategy backtest.

```shell
# Specify the GPU for inference
python finetune/qlib_test.py --device cuda:0
```

The script will output a detailed performance analysis in your console and generate a plot showing the cumulative return curves of your strategy against the benchmark, similar to the one below:

<p align="center">
    <img src="figures/backtest_result_example.png" alt="Backtest Example" align="center" width="700px" />
</p>

#### Repeated-seed CPU evaluation

To measure sensitivity to the sampled instrument universe and inference randomness, run the CPU baseline over several fixed seeds. The runner defaults to five seeds, 50 instruments, one forecast sample, and the June 1–September 20, 2020 window. It uses the pretrained model paths from `finetune/config.py`; pass `--tokenizer-path` and `--model-path` to evaluate other checkpoints.

```shell
python finetune/evaluate_backtest_seeds.py --device cpu
```

Each seed writes predictions, metrics, and a cumulative-return plot to its own subdirectory under `outputs/backtest_results/`. The runner writes mean and sample standard deviation summaries for annualized excess return, excess information ratio, annualized Sharpe ratio, and total portfolio return to `outputs/backtest_results/seed_evaluation/summary.csv`. CPU inference can take a long time; reduce the date range or run on a supported accelerator to shorten evaluation.

#### Naive trend and GARCH baselines

Install the `arch` dependency from `requirements.txt`, then compare a 20-day moving-average trend signal and rolling AR(1)-GARCH(1,1) forecasts against saved Kronos metrics:

```shell
python baselines/baseline_eval.py
```

By default, the evaluator runs the January–May 2020 crash and June–September 2020 bull windows, forecasts 10 trading days ahead, and holds the top 50 signals. When saved Kronos predictions for a window are available, the baseline reuses those exact sampled instruments for comparison; otherwise it samples up to 80 eligible instruments shared across the selected windows using seed 100. GARCH is refit every five trading days to keep evaluation tractable, reusing the latest forecasts between fits. It uses `test_data.pkl` when that split covers the requested dates and training history; otherwise it reads raw daily closes from the configured Qlib provider. The long-only portfolio applies 10 bps commission per side, half the 10 bps quoted spread per trade side, and 5 bps slippage per side. Results and any matching Kronos `mean`/`min` metrics are written to `outputs/backtest_results/baseline_eval/baseline_comparison.csv` and `baseline_metrics.json`. Kronos results retain their configured Qlib costs; the report records their source and does not claim that cost assumptions are identical. Configure `--data-path`, `--max-symbols`, `--top-k`, training window, forecast horizon, trend window, GARCH refit interval, and cost assumptions from the command line as needed.

### 💡 From Demo to Production: Important Considerations

*   **Raw Signals vs. Pure Alpha**: The signals generated by the model in this demo are raw predictions. In a real-world quantitative workflow, these signals would typically be fed into a portfolio optimization model. This model would apply constraints to neutralize exposure to common risk factors (e.g., market beta, style factors like size and value), thereby isolating the **"pure alpha"** and improving the strategy's robustness.
*   **Data Handling**: The provided `QlibDataset` is an example. For different data sources or formats, you will need to adapt the data loading and preprocessing logic.
*   **Strategy and Backtesting Complexity**: The simple top-K strategy used here is a basic starting point. Production-level strategies often incorporate more complex logic for portfolio construction, dynamic position sizing, and risk management (e.g., stop-loss/take-profit rules). Furthermore, a high-fidelity backtest should meticulously model transaction costs, slippage, and market impact to provide a more accurate estimate of real-world performance.

> **📝 AI-Generated Comments**: Please note that many of the code comments within the `finetune/` directory were generated by an AI assistant (Gemini 2.5 Pro) for explanatory purposes. While they aim to be helpful, they may contain inaccuracies. We recommend treating the code itself as the definitive source of logic.

## 📖 Citation

If you use Kronos in your research, we would appreciate a citation to our [paper](https://arxiv.org/abs/2508.02739):

```
@misc{shi2025kronos,
      title={Kronos: A Foundation Model for the Language of Financial Markets}, 
      author={Yu Shi and Zongliang Fu and Shuo Chen and Bohan Zhao and Wei Xu and Changshui Zhang and Jian Li},
      year={2025},
      eprint={2508.02739},
      archivePrefix={arXiv},
      primaryClass={q-fin.ST},
      url={https://arxiv.org/abs/2508.02739}, 
}
```

## 📜 License 
This project is licensed under the [MIT License](./LICENSE).
