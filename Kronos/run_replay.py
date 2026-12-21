"""Run the A1-A6 trading architecture against a historical OHLCV CSV.

Example:
    python run_replay.py --data data/historical_prices.csv --device cpu

Set KRONOS_RISK_HMAC_KEY to a secret of at least 32 bytes before running.
The default commission is an illustrative USD 0.005 per unit; override it for
the instrument and broker being tested.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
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
from services.strategy_profile import StrategyProfile


INITIAL_EQUITY = 100_000.0
DEFAULT_COMMISSION_PER_UNIT = 0.005
SYNTHETIC_SAMPLE_ROWS = 2_000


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
    parser.add_argument(
        "--symbol",
        default=None,
        help="Approved T+0 instrument symbol from the active risk registry",
    )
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
    parser.add_argument("--lookback", type=int, default=None)
    parser.add_argument("--pred-len", type=int, default=None)
    parser.add_argument("--risk-window", type=int, default=None)
    parser.add_argument("--timeframe", choices=("1m","5m","15m","30m","1h","4h","1d"), default=None)
    parser.add_argument("--bar-timestamp-convention", choices=("start","end"), default="start")
    parser.add_argument("--n-paths", type=int, default=None)
    parser.add_argument(
        "--model-sha256",
        default=None,
        help="Required SHA-256 pin for the loaded model state_dict",
    )
    parser.add_argument(
        "--tokenizer-sha256",
        default=None,
        help="Required SHA-256 pin for the loaded tokenizer state_dict",
    )
    parser.add_argument("--profile", type=Path, default=PROJECT_ROOT / "config" / "profiles" / "xauusdt_1d_v1.yaml")
    parser.add_argument("--override", action="append", default=[], help="Explicit profile override (key=value)")
    events = parser.add_mutually_exclusive_group()
    events.add_argument("--events", action="store_true", help="Require and apply event calendar")
    events.add_argument("--no-events", action="store_true", help="Replay with explicit no-events mode")
    parser.add_argument("--seed", type=int, default=42, help="Replay RNG seed")
    parser.add_argument(
        "--max-data-age-seconds",
        type=float,
        default=86_400.0,
        help="Maximum age of market data and heartbeat timestamps",
    )
    parser.add_argument(
        "--bars",
        type=int,
        default=SYNTHETIC_SAMPLE_ROWS,
        help="Synthetic dataset length when generating input data (default: 2000)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Replay stride in bars between evaluated windows (default: 5)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate synthetic input data even when --data already exists",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print resolved input-window and per-run A3 gate diagnostics",
    )
    parser.add_argument("--spread-bps", type=float, default=None)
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
        raise ValueError(
            f"{environment_variable} is required; set it to a secret of at least "
            "32 bytes before starting replay."
        )
    secret_bytes = secret.encode("utf-8")
    if len(secret_bytes) < 32:
        raise ValueError(f"{environment_variable} must contain at least 32 bytes")
    return secret_bytes


def generate_synthetic_csv(path: Path, *, rows: int = SYNTHETIC_SAMPLE_ROWS) -> Path:
    """Write deterministic OHLCV data with distinct market regimes."""
    if rows < 2:
        raise ValueError("Synthetic sample must contain at least two rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261107)
    timestamps = pd.date_range("2020-01-02", periods=rows, freq="D")
    phase_edges = np.asarray([0.35, 0.60, 0.80, 1.0]) * rows
    up_end, range_end, pullback_end, _ = phase_edges.astype(int)
    returns = np.empty(rows)
    returns[:up_end] = rng.normal(0.0007, 0.004, up_end)
    range_size = range_end - up_end
    returns[up_end:range_end] = (
        rng.normal(0.0, 0.0025, range_size)
        + 0.003 * np.sin(np.arange(range_size) * 2 * np.pi / 24)
    )
    pullback_size = pullback_end - range_end
    returns[range_end:pullback_end] = rng.normal(
        -0.0014, 0.010, pullback_size
    )
    returns[pullback_end:] = rng.normal(
        0.0008, 0.005, rows - pullback_end
    )

    close = 100.0 * np.exp(np.cumsum(returns))
    regime_volatility = np.empty(rows)
    regime_volatility[:up_end] = 0.006
    regime_volatility[up_end:range_end] = 0.004
    regime_volatility[range_end:pullback_end] = 0.020
    regime_volatility[pullback_end:] = 0.009
    gap = rng.normal(0.0, regime_volatility * 0.12, rows)
    open_price = np.concatenate(([100.0], close[:-1])) * np.exp(gap)
    wick_scale = rng.uniform(0.15, 0.75, size=(2, rows))
    upper_wick = np.maximum(open_price, close) * regime_volatility * wick_scale[0]
    lower_wick = np.minimum(open_price, close) * regime_volatility * wick_scale[1]
    high = np.maximum(open_price, close) + upper_wick
    low = np.minimum(open_price, close) - lower_wick
    low = np.maximum(low, np.finfo(float).tiny)
    volume_multiplier = np.ones(rows)
    volume_multiplier[range_end:pullback_end] = 2.2
    volume_multiplier[pullback_end:] = 1.3
    volume = (
        80_000
        * volume_multiplier
        * (1 + np.minimum(np.abs(returns) / 0.02, 2.0))
        * rng.lognormal(mean=0.0, sigma=0.35, size=rows)
    ).astype(np.int64)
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


def _replay_diagnostics(
    audit_path: Path, run_id: str
) -> tuple[int, Counter[str], int, int]:
    """Summarize A3/A4 decisions and completed trades for one replay run."""
    rejection_reasons: Counter[str] = Counter()
    setups_proposed = 0
    risk_vetoes = 0
    executed_trades = 0
    with audit_path.open(encoding="utf-8") as audit_file:
        for line_number, line in enumerate(audit_file, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid audit JSON on line {line_number}: {error}"
                ) from error
            if event.get("run_id") != run_id:
                continue
            payload = event.get("payload")
            if payload is None and isinstance(event.get("payload_json"), str):
                payload = json.loads(event["payload_json"])
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Audit payload on line {line_number} must be a JSON object"
                )
            if event.get("component") == "A3" and event.get(
                "event_type"
            ) == "trigger_decision":
                setups_proposed += int(payload.get("proposal") is not None)
                rejection_reasons.update(payload.get("rejection_reasons", ()))
            elif event.get("component") == "A4" and event.get(
                "event_type"
            ) == "risk_veto":
                risk_vetoes += 1
            elif event.get("event_type") == "trade_outcome":
                executed_trades += 1
    return setups_proposed, rejection_reasons, risk_vetoes, executed_trades


def _read_a3_debug_events(audit_path: Path, run_id: str) -> list[dict[str, object]]:
    events = []
    with audit_path.open(encoding="utf-8") as audit_file:
        for line_number, line in enumerate(audit_file, start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid audit JSON on line {line_number}: {error}"
                ) from error
            if (
                event.get("run_id") != run_id
                or event.get("component") != "A3"
                or event.get("event_type") != "trigger_decision"
            ):
                continue
            payload = event.get("payload")
            if payload is None and isinstance(event.get("payload_json"), str):
                payload = json.loads(event["payload_json"])
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Audit payload on line {line_number} must be a JSON object"
                )
            events.append(
                {
                    "decision_id": event.get("decision_id"),
                    "approved": payload.get("approved"),
                    "rejection_reasons": payload.get("rejection_reasons", []),
                    "kronos_edge": payload.get("kronos_edge"),
                    "round_trip_cost": payload.get("round_trip_cost"),
                    "normalized_entropy": payload.get("normalized_entropy"),
                    "efficiency_ratio": payload.get("efficiency_ratio"),
                    "regime_multiplier": payload.get("regime_multiplier"),
                    "sigma_alpha": payload.get("sigma_alpha"),
                    "net_alpha": payload.get("net_alpha"),
                    "net_edge_threshold": payload.get("net_edge_threshold"),
                }
            )
    return events


def _replay_window_count(
    rows: int,
    *,
    lookback: int,
    pred_len: int,
    stride: int,
) -> int:
    return len(range(lookback, rows - pred_len + 1, stride))


def _timeframe_timedelta(timeframe: str) -> pd.Timedelta:
    return {
        "1m": pd.Timedelta(minutes=1),
        "5m": pd.Timedelta(minutes=5),
        "15m": pd.Timedelta(minutes=15),
        "30m": pd.Timedelta(minutes=30),
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
    }[timeframe]


def normalize_replay_timestamps(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    bar_timestamp_convention: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Replay frame must have a DatetimeIndex")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Replay timestamps must be monotonic")
    if frame.index.has_duplicates:
        raise ValueError("Replay timestamps must be unique")
    normalized = frame.copy()
    if bar_timestamp_convention == "end":
        normalized.index = pd.DatetimeIndex(
            normalized.index - _timeframe_timedelta(timeframe),
            name="timestamps",
        )
        if not normalized.index.is_monotonic_increasing or normalized.index.has_duplicates:
            raise ValueError("Normalized replay timestamps are not monotonic and unique")
    diffs = normalized.index.to_series().diff().dropna()
    expected = _timeframe_timedelta(timeframe)
    gaps = tuple(
        {
            "from": str(current - delta),
            "to": str(current),
            "observed_seconds": float(delta.total_seconds()),
        }
        for current, delta in diffs.items()
        if delta > expected * 1.5
    )
    gap_count = int(sum(delta > expected * 1.5 for delta in diffs))
    report = {
        "timeframe": timeframe,
        "bar_timestamp_convention": bar_timestamp_convention,
        "normalized_to_start": bar_timestamp_convention == "end",
        "row_count": len(normalized),
        "gap_count": gap_count,
        "gaps": gaps,
    }
    normalized.attrs["gap_report"] = report
    return normalized, report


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
    try:
        component = component_class.from_pretrained(
            source,
            local_files_only=local_files_only,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Unable to load pretrained {label} {identifier!r}; required weights "
            "are absent or unavailable. Supply a valid local checkpoint or "
            "restore Hub access, then provide its SHA-256 pin."
        ) from error
    print(f"Loaded {label} in {time.perf_counter() - started:.1f}s.", flush=True)
    return component


def _resolve_profile_settings(
    args: argparse.Namespace,
    profile: StrategyProfile,
) -> tuple[dict[str, object], tuple[str, ...]]:
    profile_values: dict[str, object] = {
        "symbol": profile.symbol,
        "timeframe": profile.timeframe,
        "lookback": profile.lookback,
        "pred_len": profile.pred_len,
        "risk_window": profile.risk_window,
        "n_paths": profile.n_paths,
        "spread_bps": profile.spread_bps,
        "volatility_target": profile.volatility_target,
        "volatility_min_multiplier": profile.volatility_min_multiplier,
        "volatility_max_multiplier": profile.volatility_max_multiplier,
        "taker_fee_bps": profile.taker_fee_bps,
        "maker_fee_bps": profile.maker_fee_bps,
        "funding_drag_bps_per_8h": profile.funding_drag_bps_per_8h,
    }
    converters = {
        "symbol": str,
        "timeframe": str,
        "lookback": int,
        "pred_len": int,
        "risk_window": int,
        "n_paths": int,
        "spread_bps": float,
        "volatility_target": float,
        "volatility_min_multiplier": float,
        "volatility_max_multiplier": float,
        "taker_fee_bps": float,
        "maker_fee_bps": float,
        "funding_drag_bps_per_8h": float,
    }
    resolved = dict(profile_values)
    recorded: dict[str, object] = {}
    for key in (
        "symbol",
        "timeframe",
        "lookback",
        "pred_len",
        "risk_window",
        "n_paths",
        "spread_bps",
        "taker_fee_bps",
        "maker_fee_bps",
        "funding_drag_bps_per_8h",
    ):
        value = getattr(args, key, None)
        if value is not None:
            resolved[key] = value
            recorded[key] = value
    for item in tuple(getattr(args, "override", ()) or ()):
        if not isinstance(item, str) or "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected key=value")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if key not in converters or not raw_value.strip():
            raise ValueError(f"Unsupported or empty --override {item!r}")
        try:
            value = converters[key](raw_value.strip())
        except ValueError as error:
            raise ValueError(f"Invalid value in --override {item!r}") from error
        if key in recorded and recorded[key] != value:
            raise ValueError(f"Conflicting values for profile setting {key!r}")
        resolved[key] = value
        recorded[key] = value
    for key, value in resolved.items():
        setattr(args, key, value)
    return resolved, tuple(f"{key}={recorded[key]}" for key in sorted(recorded))


def build_replay(
    args: argparse.Namespace,
) -> tuple[ReplayRunner, OrderManagementSystem, pd.DataFrame, str]:
    if args.bars < 2:
        raise ValueError("--bars must be at least two")
    if args.step < 1:
        raise ValueError("--step must be at least one")
    if args.max_bars is not None and args.max_bars < 1:
        raise ValueError("--max-bars must be positive")
    profile_path = getattr(args, "profile", PROJECT_ROOT / "config" / "profiles" / "xauusdt_1d_v1.yaml")
    profile = StrategyProfile.load(profile_path)
    profile_settings, overrides = _resolve_profile_settings(args, profile)
    if args.spread_bps < 0:
        raise ValueError("--spread-bps cannot be negative")
    if args.commission_per_unit < 0:
        raise ValueError("--commission-per-unit cannot be negative")
    if args.risk_window < 250:
        raise ValueError("--risk-window must be at least 250")

    if args.regenerate or not args.data.is_file():
        generate_synthetic_csv(args.data, rows=args.bars)
    frame = load_market_data(args.data)
    frame, gap_report = normalize_replay_timestamps(
        frame,
        timeframe=args.timeframe,
        bar_timestamp_convention=args.bar_timestamp_convention,
    )
    frame.attrs["gap_report"] = gap_report
    frame.attrs["strategy_profile"] = {
        "name": profile.name,
        "sha256": profile.sha256,
        **profile_settings,
        "overrides": list(overrides),
        "events": "enabled" if getattr(args, "events", False) else "disabled",
    }
    if args.max_bars is not None:
        frame = frame.iloc[: args.max_bars]
    required_rows = args.lookback + args.pred_len
    if len(frame) < required_rows:
        raise ValueError(
            f"CSV has {len(frame)} valid bars; at least {required_rows} are required "
            "for the configured lookback and prediction length."
        )
    if args.n_paths < 100:
        raise ValueError("--n-paths must be at least 100 for replay inference")
    if args.debug:
        expected_windows = _replay_window_count(
            len(frame),
            lookback=args.lookback,
            pred_len=args.pred_len,
            stride=args.step,
        )
        print(
            f"Replay input: {args.data} | {len(frame)} valid rows | "
            f"--bars={args.bars} (generation target only) | "
            f"lookback={args.lookback} | pred_len={args.pred_len} | "
            f"step={args.step} | expected windows={expected_windows}"
        )
        if args.regenerate:
            print("--regenerate will replace the selected input with synthetic OHLCV.")

    secret = _load_risk_secret(args.risk_secret_env)
    for label, digest in (
        ("--model-sha256", args.model_sha256),
        ("--tokenizer-sha256", args.tokenizer_sha256),
    ):
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
        ):
            raise ValueError(f"{label} is required and must be a SHA-256 hex digest")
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
        seed=args.seed,
        model_identifier=args.model,
        tokenizer_identifier=args.tokenizer,
        expected_model_sha256=args.model_sha256,
        expected_tokenizer_sha256=args.tokenizer_sha256,
    )
    frame.attrs["strategy_profile"]["loaded_model_sha256"] = forecaster.model_sha256
    frame.attrs["strategy_profile"]["loaded_tokenizer_sha256"] = (
        forecaster.tokenizer_sha256
    )

    risk_limits = getattr(args, "risk_limits", None)
    if risk_limits is None:
        risk_limits = RiskLimits(
            min_risk_pct=0.0025,
            max_risk_pct=0.02,
            daily_loss_limit_pct=0.015,
            max_drawdown_pct=0.04,
            max_var_pct_equity=0.03,
            max_es_pct_equity=0.05,
            drawdown_tiers=((0.01, 0.75), (0.02, 0.50), (0.03, 0.25)),
        )
    if not isinstance(risk_limits, RiskLimits):
        raise TypeError("risk_limits must be a RiskLimits instance")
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
        risk_window=args.risk_window,
        timeframe=args.timeframe,
        bar_timestamp_convention=args.bar_timestamp_convention,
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
        max_data_age_seconds=args.max_data_age_seconds,
        volatility_target=float(profile_settings["volatility_target"]),
        volatility_min_multiplier=float(
            profile_settings["volatility_min_multiplier"]
        ),
        volatility_max_multiplier=float(
            profile_settings["volatility_max_multiplier"]
        ),
        taker_fee_bps=float(profile_settings["taker_fee_bps"]),
        maker_fee_bps=float(profile_settings["maker_fee_bps"]),
        funding_drag_bps_per_8h=float(
            profile_settings["funding_drag_bps_per_8h"]
        ),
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
        report = runner.run(
            frame,
            symbol=symbol,
            stride=args.step,
            seed=args.seed,
        )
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
        (
            setups_proposed,
            rejection_reasons,
            risk_vetoes,
            executed_trades,
        ) = _replay_diagnostics(args.audit, report["run_id"])
        print("\nReplay diagnostics")
        print(f"Bars evaluated:       {report['bars_processed']}")
        print(f"Setups proposed:      {setups_proposed}")
        print(f"A4 risk vetoes:       {risk_vetoes}")
        print(f"Executed trades:      {executed_trades}")
        print("A3 rejection reasons:")
        if rejection_reasons:
            for reason, count in sorted(rejection_reasons.items()):
                print(f"  {reason}: {count}")
        else:
            print("  none")
        if args.debug:
            debug_events = _read_a3_debug_events(args.audit, report["run_id"])
            print(f"\nA3 gate debug: {len(debug_events)} decisions")
            for event in debug_events[:10]:
                print(
                    "  "
                    f"{event['decision_id']}: "
                    f"edge={event['kronos_edge']}, "
                    f"m_regime={event['regime_multiplier']}, "
                    f"net_alpha={event['net_alpha']}, "
                    f"sigma_alpha={event['sigma_alpha']}, "
                    f"threshold={event['net_edge_threshold']}, "
                    f"entropy={event['normalized_entropy']}, "
                    f"ER={event['efficiency_ratio']}, "
                    f"reasons={event['rejection_reasons']}"
                )
            if len(debug_events) > 10:
                print(f"  ... {len(debug_events) - 10} additional decisions")
        return 0
    except Exception as error:
        print(f"Replay failed: {error}", file=sys.stderr)
        return 1
    finally:
        if oms is not None:
            oms.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
