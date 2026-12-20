"""Console replay job assembly using the existing replay/risk services."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from services.agents.macro_agent import MacroAgent
from services.audit.audit_service import AuditService
from services.execution.oms import MockBroker, OrderManagementSystem
from services.replay.replay_runner import ReplayConfig, ReplayRunner, load_market_data
from services.risk.risk_gate import RiskGate, RiskLimits

from .models import ReplayJobRequest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INITIAL_EQUITY = 100_000.0
RISK_SECRET_ENV = "KRONOS_RISK_HMAC_KEY"


class StubForecaster:
    """Seeded statistical forecaster for fast, offline console demonstrations."""

    model_identifier = "stub-forecaster-v1"
    tokenizer_identifier = "stub-tokenizer-v1"

    def __init__(self, *, seed: int, n_paths: int) -> None:
        self.seed = seed
        self.n_paths = n_paths
        self._rng = np.random.default_rng(seed)

    def set_seed(self, seed: int) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def forecast(
        self,
        *,
        bars_df: pd.DataFrame,
        x_ts: pd.Series,
        y_ts: pd.Series,
        pred_len: int,
    ) -> dict[str, Any]:
        if len(bars_df) != len(x_ts) or len(y_ts) != pred_len:
            raise ValueError("Stub forecast inputs do not match the requested horizon")
        closes = bars_df["close"].to_numpy(dtype=float)
        returns = np.diff(np.log(closes))
        mean_return = float(np.mean(returns[-32:])) if returns.size else 0.0
        bar_volatility = (
            float(np.std(returns[-32:], ddof=1))
            if returns.size > 1
            else 0.0001
        )
        if not math.isfinite(bar_volatility):
            raise ValueError("Stub forecast volatility is not finite")
        horizon_mean = mean_return * pred_len
        horizon_std = max(bar_volatility * math.sqrt(pred_len), 1e-6)
        path_returns = self._rng.normal(
            horizon_mean,
            horizon_std,
            size=self.n_paths,
        )
        terminal_prices = closes[-1] * np.exp(path_returns)
        return {
            "entry_price": float(closes[-1]),
            "pred_len": pred_len,
            "seed": self.seed,
            "model_identifier": self.model_identifier,
            "tokenizer_identifier": self.tokenizer_identifier,
            "summary": {
                "confidence_score": 0.5,
                "path_summary": {
                    "terminal_return_mean": float(np.mean(path_returns)),
                    "terminal_return_std": float(np.std(path_returns)),
                    "terminal_close_mean": float(np.mean(terminal_prices)),
                    "terminal_return_samples": path_returns.tolist(),
                },
            },
        }


def resolve_data_file(data_dir: Path, data_file: str) -> Path:
    root = data_dir.resolve()
    candidate = (root / data_file).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("data_file must remain inside the configured data directory") from error
    if candidate.suffix.lower() != ".csv" or not candidate.is_file():
        raise ValueError("data_file must reference an existing CSV in the data directory")
    return candidate


def execute_replay(
    request: ReplayJobRequest,
    run_id: str,
    progress_callback: Callable[[int, int], None],
    *,
    data_dir: Path,
    runs_dir: Path,
    risk_limits: RiskLimits | None = None,
    control_plane: Any | None = None,
) -> tuple[Mapping[str, Any], str, str, Mapping[str, Any]]:
    secret = os.environ.get(RISK_SECRET_ENV)
    if secret is None or len(secret.encode("utf-8")) < 32:
        raise RuntimeError("Replay risk signing key is not configured")

    data_path = resolve_data_file(data_dir, request.data_file)
    frame = load_market_data(data_path)
    if request.bars is not None:
        frame = frame.iloc[-request.bars :]
    if len(frame) < request.lookback + request.pred_len:
        raise ValueError("Replay data has fewer rows than lookback + pred_len")

    active_limits = risk_limits or _replay_risk_limits()
    run_directory = runs_dir / run_id
    audit_path = run_directory / "audit.jsonl"
    spread = float(frame["close"].median()) * request.spread_bps / 10_000
    if request.forecaster_mode == "stub":
        runner, oms = _build_stub_runner(
            request,
            secret=secret.encode("utf-8"),
            spread=spread,
            audit_path=audit_path,
            risk_limits=active_limits,
        )
    else:
        runner, oms = _build_kronos_runner(
            request,
            data_path=data_path,
            audit_path=audit_path,
            risk_limits=active_limits,
        )

    registered = False
    try:
        if control_plane is not None:
            control_plane.register_oms(run_id, oms)
            registered = True
            runner.stop_requested = control_plane.should_stop_replay
            runner.telemetry_callback = (
                lambda values: control_plane.update_telemetry(run_id, dict(values))
            )
        report = runner.run(
            frame,
            symbol=request.symbol,
            stride=request.step,
            seed=request.seed,
            run_id=run_id,
            progress_callback=progress_callback,
        )
        model_revision = getattr(
            runner.forecaster,
            "model_fingerprint",
            getattr(runner.forecaster, "model_identifier", "unknown"),
        )
        tokenizer_revision = getattr(
            runner.forecaster,
            "tokenizer_identifier",
            "unknown",
        )
        return (
            dict(report),
            str(model_revision),
            str(tokenizer_revision),
            report.artifacts,
        )
    finally:
        if registered:
            control_plane.unregister_oms(run_id)
        oms.shutdown()


def _build_stub_runner(
    request: ReplayJobRequest,
    *,
    secret: bytes,
    spread: float,
    audit_path: Path,
    risk_limits: RiskLimits | None = None,
) -> tuple[ReplayRunner, OrderManagementSystem]:
    risk_gate = RiskGate(
        secret,
        limits=risk_limits or _replay_risk_limits(),
    )
    broker = MockBroker(
        initial_equity=INITIAL_EQUITY,
        auto_fill=True,
        fill_price_provider=lambda approval: approval.entry_price
        + (spread / 2 if approval.side == "long" else -spread / 2),
    )
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    macro_agent = _no_event_macro_agent()
    config = _replay_config(request, spread)
    runner = ReplayRunner(
        forecaster=StubForecaster(seed=request.seed, n_paths=request.n_paths),
        macro_agent=macro_agent,
        risk_gate=risk_gate,
        oms=oms,
        audit_service=AuditService(audit_path),
        config=config,
    )
    return runner, oms


def _build_kronos_runner(
    request: ReplayJobRequest,
    *,
    data_path: Path,
    audit_path: Path,
    risk_limits: RiskLimits | None = None,
) -> tuple[ReplayRunner, OrderManagementSystem]:
    from run_replay import build_replay

    args = argparse.Namespace(
        bars=request.bars or 2_000,
        commission_per_unit=request.commission_per_unit,
        data=data_path,
        debug=False,
        device=request.device,
        lookback=request.lookback,
        risk_window=request.risk_window,
        timeframe=request.timeframe,
        bar_timestamp_convention=request.bar_timestamp_convention,
        max_bars=None,
        max_data_age_seconds=86_400.0,
        model=request.model,
        n_paths=request.n_paths,
        pred_len=request.pred_len,
        regenerate=False,
        risk_secret_env=RISK_SECRET_ENV,
        seed=request.seed,
        spread_bps=request.spread_bps,
        step=request.step,
        symbol=request.symbol,
        tokenizer=request.tokenizer,
        audit=audit_path,
        risk_limits=risk_limits or _replay_risk_limits(),
        profile=Path(request.profile),
        override=list(request.overrides),
        events=False,
        no_events=True,
    )
    runner, oms, _, _ = build_replay(args)
    return runner, oms


def _replay_config(request: ReplayJobRequest, spread: float) -> ReplayConfig:
    return ReplayConfig(
        lookback=request.lookback,
        pred_len=request.pred_len,
        risk_window=request.risk_window,
        timeframe=request.timeframe,
        bar_timestamp_convention=request.bar_timestamp_convention,
        initial_equity=INITIAL_EQUITY,
        risk_pct=0.005,
        contract_value=1.0,
        max_slippage=spread / 2,
        spread=spread,
        commission=request.commission_per_unit,
        slippage=0.0,
        max_spread=spread * 2,
        market_spread_normal=True,
        minimum_risk_reward=1.5,
        commission_per_unit=request.commission_per_unit,
        periods_per_year=252,
        max_data_age_seconds=86_400.0,
    )


def _replay_risk_limits() -> RiskLimits:
    return RiskLimits(
        min_risk_pct=0.0025,
        max_risk_pct=0.02,
        daily_loss_limit_pct=0.015,
        max_drawdown_pct=0.04,
        max_var_pct_equity=0.03,
        max_es_pct_equity=0.05,
        drawdown_tiers=((0.01, 0.75), (0.02, 0.50), (0.03, 0.25)),
    )


def _no_event_macro_agent() -> MacroAgent:
    return MacroAgent(
        lambda prompt, text: {
            "event_type": "Other",
            "expected_impact": 0.0,
            "confidence": 1.0,
            "blackout_active": False,
            "scheduled_at": None,
        }
    )


__all__ = ["StubForecaster", "execute_replay", "resolve_data_file"]
