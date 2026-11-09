"""Run the A1-A6 trading architecture against a historical OHLCV CSV.

Example:
    python run_replay.py --data data/historical_prices.csv --device cpu

Set KRONOS_RISK_HMAC_KEY to a secret of at least 32 bytes before running.
The default commission is an illustrative USD 0.005 per unit; override it for
the instrument and broker being tested.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Sequence

from huggingface_hub import try_to_load_from_cache
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import Kronos, KronosTokenizer
from services.agents.macro_agent import MacroAgent
from services.agents.trigger_agent import evaluate_trade_setup as TriggerAgent
from services.audit.audit_service import AuditService
from services.execution.oms import MockBroker, OrderManagementSystem
from services.forecaster_service import KronosForecaster as ForecasterService
from services.replay.replay_runner import ReplayConfig, ReplayRunner, load_market_data
from services.risk.risk_gate import RiskGate, RiskLimits


INITIAL_EQUITY = 100_000.0
SPREAD_BPS = 1.0
DEFAULT_COMMISSION_PER_UNIT = 0.005
SYNTHETIC_SAMPLE_ROWS = 520


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a historical A1-A6 replay using a paper-only broker."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "historical_prices.csv",
        help="OHLCV CSV path (default: data/historical_prices.csv)",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=PROJECT_ROOT / "audit_replay_run.jsonl",
        help="Append-only JSONL audit log path",
    )
    parser.add_argument("--symbol", default=None, help="Instrument symbol")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu, cuda, ...)")
    parser.add_argument(
        "--model",
        default="NeoQuasar/Kronos-small",
        help="Kronos model repository or local checkpoint",
    )
    parser.add_argument(
        "--tokenizer",
        default="NeoQuasar/Kronos-Tokenizer-base",
        help="Kronos tokenizer repository or local checkpoint",
    )
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--pred-len", type=int, default=120)
    parser.add_argument("--n-paths", type=int, default=30)
    parser.add_argument("--spread-bps", type=float, default=SPREAD_BPS)
    parser.add_argument(
        "--commission-per-unit",
        type=float,
        default=DEFAULT_COMMISSION_PER_UNIT,
        help="Commission per unit in account currency (default: illustrative $0.005)",
    )
    parser.add_argument(
        "--risk-secret-env",
        default="KRONOS_RISK_HMAC_KEY",
        help="Environment variable containing the A4 HMAC secret",
    )
    parser.add_argument(
        "--max-bars",
        type=int,
        default=None,
        help="Optional limit on input rows for a faster smoke test",
    )
    return parser.parse_args(argv)


def _load_risk_secret(environment_variable: str) -> bytes:
    secret = os.environ.get(environment_variable)
    if secret is None:
        secret_bytes = secrets.token_bytes(32)
        print(
            f"{environment_variable} is unset; using a temporary process-local "
            "HMAC key for this paper replay only."
        )
        return secret_bytes
    secret_bytes = secret.encode("utf-8")
    if len(secret_bytes) < 32:
        raise ValueError(f"{environment_variable} must contain at least 32 bytes")
    return secret_bytes


def generate_synthetic_csv(path: Path, *, rows: int = SYNTHETIC_SAMPLE_ROWS) -> Path:
    """Write deterministic, valid OHLCV bars when no input CSV is available."""
    if rows < 2:
        raise ValueError("Synthetic sample must contain at least two rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261107)
    timestamps = pd.date_range("2020-01-02", periods=rows, freq="D")
    returns = rng.normal(loc=0.0002, scale=0.012, size=rows)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_price = np.concatenate(([100.0], close[:-1]))
    wick = rng.uniform(0.001, 0.012, size=rows)
    high = np.maximum(open_price, close) * (1 + wick)
    low = np.minimum(open_price, close) * (1 - wick)
    volume = rng.integers(10_000, 250_000, size=rows)
    pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    ).to_csv(path, index=False)
    print(f"Generated {rows} deterministic synthetic OHLCV bars at {path}")
    return path


def _resolve_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _load_pretrained_component(component_class, identifier: str, label: str):
    local_path = Path(identifier).expanduser()
    if local_path.is_dir():
        source = str(local_path.resolve())
        local_files_only = True
        location = "local checkpoint"
    else:
        source = identifier
        cached_config = try_to_load_from_cache(identifier, "config.json")
        cached_weights = any(
            isinstance(try_to_load_from_cache(identifier, filename), str)
            for filename in ("model.safetensors", "pytorch_model.bin")
        )
        local_files_only = isinstance(cached_config, str) and cached_weights
        location = "local Hugging Face cache" if local_files_only else "Hugging Face Hub"

    print(f"Loading {label} from {location}...", flush=True)
    started = time.perf_counter()
    component = component_class.from_pretrained(
        source,
        local_files_only=local_files_only,
    )
    print(f"Loaded {label} in {time.perf_counter() - started:.1f}s.", flush=True)
    return component


def build_replay(
    args: argparse.Namespace,
) -> tuple[ReplayRunner, OrderManagementSystem, pd.DataFrame, str]:
    if args.max_bars is not None and args.max_bars < 1:
        raise ValueError("--max-bars must be positive")
    if args.spread_bps < 0:
        raise ValueError("--spread-bps cannot be negative")
    if args.commission_per_unit < 0:
        raise ValueError("--commission-per-unit cannot be negative")

    if not args.data.is_file():
        generate_synthetic_csv(args.data)
    frame = load_market_data(args.data)
    if args.max_bars is not None:
        frame = frame.iloc[: args.max_bars]
    required_rows = args.lookback + args.pred_len
    if len(frame) < required_rows:
        raise ValueError(
            f"CSV has {len(frame)} valid bars; at least {required_rows} are required "
            "for the configured lookback and prediction length."
        )
    if not 1 <= args.n_paths:
        raise ValueError("--n-paths must be at least one")

    secret = _load_risk_secret(args.risk_secret_env)
    device = _resolve_device(args.device)
    print(f"Preparing Kronos on {device}...", flush=True)
    tokenizer = _load_pretrained_component(
        KronosTokenizer, args.tokenizer, "tokenizer"
    )
    model = _load_pretrained_component(Kronos, args.model, "model")
    forecaster = ForecasterService(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_context=512,
        n_paths=args.n_paths,
    )

    risk_limits = RiskLimits(
        min_risk_pct=0.0025,
        max_risk_pct=0.02,
        daily_loss_limit_pct=0.05,
        max_drawdown_pct=0.15,
        max_var_pct_equity=0.03,
        max_es_pct_equity=0.05,
        drawdown_tiers=((0.05, 0.75), (0.10, 0.50)),
    )
    risk_gate = RiskGate(secret, limits=risk_limits)

    spread = float(frame["close"].median()) * args.spread_bps / 10_000
    broker = MockBroker(
        initial_equity=INITIAL_EQUITY,
        auto_fill=True,
        fill_price_provider=lambda approval: approval.entry_price
        + (spread / 2 if approval.side == "long" else -spread / 2),
    )
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    macro_agent = MacroAgent(
        lambda prompt, text: {
            "event_type": "Other",
            "expected_impact": 0.0,
            "confidence": 1.0,
            "blackout_active": False,
            "scheduled_at": None,
        }
    )
    audit_service = AuditService(args.audit)

    commission = args.commission_per_unit
    config = ReplayConfig(
        lookback=args.lookback,
        pred_len=args.pred_len,
        initial_equity=INITIAL_EQUITY,
        risk_pct=0.005,
        contract_value=1.0,
        max_slippage=spread / 2,
        spread=spread,
        commission=commission,
        slippage=0.0,
        max_spread=spread * 2,
        market_spread_normal=True,
        minimum_risk_reward=1.5,
        commission_per_unit=commission,
        periods_per_year=252,
    )
    runner = ReplayRunner(
        forecaster=forecaster,
        macro_agent=macro_agent,
        risk_gate=risk_gate,
        oms=oms,
        audit_service=audit_service,
        config=config,
        trigger_evaluator=TriggerAgent,
    )
    symbol = args.symbol or args.data.stem
    return runner, oms, frame, symbol


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    oms: OrderManagementSystem | None = None
    try:
        runner, oms, frame, symbol = build_replay(args)
        report = runner.run(frame, symbol=symbol)
        print("\nHistorical replay performance")
        print(f"Symbol:               {report['symbol']}")
        print(f"Bars processed:       {report['bars_processed']}")
        print(f"Trades:               {report['trades']}")
        print(f"Win Rate:             {report['win_rate']:.2%}")
        profit_factor = report["profit_factor"]
        print(
            "Profit Factor:        "
            + (f"{profit_factor:.4f}" if profit_factor is not None else "N/A")
        )
        print(f"Sharpe Ratio:         {report['sharpe_ratio']:.4f}")
        print(f"Maximum Drawdown:     {report['maximum_drawdown']:.2%}")
        print(f"Average Slippage:     {report['average_slippage']:.6f}")
        print(f"Net P&L:              {report['net_pnl']:.2f}")
        print(f"Final Equity:         {report['final_equity']:.2f}")
        print(f"Audit Log:            {args.audit}")
        return 0
    except Exception as error:
        print(f"Replay failed: {error}", file=sys.stderr)
        return 1
    finally:
        if oms is not None:
            oms.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
