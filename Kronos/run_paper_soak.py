"""Supervise a continuous paper/trial trading cycle with fail-closed controls."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import importlib
import json
import logging
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from services.audit.audit_service import AuditService
from services.execution.brokers import (
    BinanceTestnetBrokerAdapter,
    OandaPracticeBrokerAdapter,
)
from services.execution.exit_supervisor import ExitSupervisor
from services.execution.oms import (
    ACTIVE_ORDER_STATES,
    MockBroker,
    OrderManagementSystem,
    OrderState,
)
from services.execution.watchdog import DeadManWatchdog
from services.forecaster_service import KronosForecaster
from services.replay.replay_runner import (
    get_live_cycle_provider,
    get_soak_cycle_provider,
)
from services.risk.risk_gate import RiskGate, RiskLimits
from services.tca import TCATracker


LOGGER = logging.getLogger("kronos.paper_soak")
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SYMBOLS = "XAU/USD,EUR/USD"
DEFAULT_STATE_FILE = PROJECT_ROOT / "logs" / "paper_soak_state.json"
DEFAULT_KILL_SWITCH_FILE = PROJECT_ROOT / "logs" / "KILL_SWITCH.flag"
DEFAULT_AUDIT_FILE = PROJECT_ROOT / "logs" / "paper_soak_audit.jsonl"
CycleRunner = Callable[..., Mapping[str, Any] | None]


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Paper-soak telemetry cannot contain NaN or infinity")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported paper-soak telemetry value: {type(value).__name__}")


def _write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as state_file:
            temp_path = Path(state_file.name)
            json.dump(
                _jsonable(payload),
                state_file,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            state_file.write("\n")
            state_file.flush()
            os.fsync(state_file.fileno())
        os.replace(temp_path, path)
    except Exception:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                LOGGER.exception("Failed to remove paper-soak temporary state file")
        raise


def _write_kill_flag(path: Path, *, operator: str, reason: str) -> None:
    payload = {
        "operator": operator,
        "reason": reason,
        "requested_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomically(path, payload)


class PaperSoakSupervisor:
    """Run injected strategy cycles while supervising OMS, audit, and health.

    A cycle provider receives ``cycle``, ``exit_supervisor``, and
    ``tca_tracker`` keyword arguments. It owns feed/forecast integration and
    must return market-state and rejection data as a mapping when available.
    """

    def __init__(
        self,
        *,
        oms: OrderManagementSystem,
        risk_gate: RiskGate,
        audit_service: AuditService,
        symbols: Sequence[str] = ("XAU/USD", "EUR/USD"),
        broker_name: str = "mock",
        cycle_runner: CycleRunner | None = None,
        max_cycles: int = 0,
        poll_seconds: float = 5.0,
        state_file: str | Path = DEFAULT_STATE_FILE,
        kill_switch_file: str | Path = DEFAULT_KILL_SWITCH_FILE,
        exit_supervisor: ExitSupervisor | None = None,
        tca_tracker: TCATracker | None = None,
        watchdog: DeadManWatchdog | None = None,
    ) -> None:
        if not isinstance(oms, OrderManagementSystem):
            raise TypeError("oms must be an OrderManagementSystem")
        if not isinstance(risk_gate, RiskGate) or oms.risk_gate is not risk_gate:
            raise TypeError("oms must use the supplied risk_gate")
        if not isinstance(audit_service, AuditService):
            raise TypeError("audit_service must be an AuditService")
        normalized_symbols = tuple(
            symbol.strip() for symbol in symbols
            if isinstance(symbol, str) and symbol.strip()
        )
        if not normalized_symbols or len(set(normalized_symbols)) != len(normalized_symbols):
            raise ValueError("symbols must contain unique, non-empty instrument names")
        if any(
            risk_gate.get_instrument_spec(symbol) is None
            or risk_gate.get_instrument_spec(symbol).settlement_mode != "T+0"
            for symbol in normalized_symbols
        ):
            raise ValueError("symbols must be approved T+0 instruments")
        if broker_name not in {"mock", "oanda_practice", "binance_testnet"}:
            raise ValueError("broker_name is not a supported paper-soak broker")
        if cycle_runner is not None and not callable(cycle_runner):
            raise TypeError("cycle_runner must be callable when supplied")
        if (
            isinstance(max_cycles, bool)
            or not isinstance(max_cycles, int)
            or max_cycles < 0
        ):
            raise ValueError("max_cycles must be a non-negative integer")
        if not math.isfinite(poll_seconds) or poll_seconds <= 0:
            raise ValueError("poll_seconds must be finite and positive")
        if watchdog is not None and not isinstance(watchdog, DeadManWatchdog):
            raise TypeError("watchdog must be a DeadManWatchdog")

        self.oms = oms
        self.risk_gate = risk_gate
        self.audit_service = audit_service
        self.symbols = normalized_symbols
        self.broker_name = broker_name
        self.cycle_runner = cycle_runner
        self.max_cycles = max_cycles
        self.poll_seconds = float(poll_seconds)
        self.state_file = Path(state_file)
        self.kill_switch_file = Path(kill_switch_file)
        self.exit_supervisor = exit_supervisor or ExitSupervisor(max_hold_bars=120)
        self.tca_tracker = tca_tracker or TCATracker()
        self.run_id = uuid.uuid4().hex
        self._stop_event = threading.Event()
        self._kill_monitor_stop = threading.Event()
        self._kill_monitor_thread: threading.Thread | None = None
        self._control_lock = threading.RLock()
        self._kill_fired = False
        self._kill_error: str | None = None
        self._cycle = 0
        self._last_cycle: dict[str, Any] = {}
        self._last_errors: list[str] = []
        self.watchdog = watchdog or DeadManWatchdog(
            oms,
            audit_service,
            check_interval_seconds=min(1.0, self.poll_seconds),
            timeout_seconds=max(5.0, self.poll_seconds * 3.0),
            run_id=self.run_id,
        )

    @property
    def running(self) -> bool:
        return not self._stop_event.is_set() and (
            self.max_cycles == 0 or self._cycle < self.max_cycles
        )

    def request_kill_switch(self, *, operator: str = "webui") -> dict[str, Any]:
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError("operator must be non-empty")
        _write_kill_flag(
            self.kill_switch_file,
            operator=operator.strip(),
            reason="operator_kill_switch_file",
        )
        self._fire_kill_switch("operator_kill_switch_file")
        if self._kill_error is not None:
            raise RuntimeError(f"Kill switch execution failed: {self._kill_error}")
        return {
            "kill_switch_file": str(self.kill_switch_file),
            "kill_switch_active": self.oms.kill_switch_active,
            "kill_switch_reason": self.oms.kill_switch_reason,
            "error": self._kill_error,
        }

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        self._kill_monitor_stop.clear()
        self._kill_monitor_thread = threading.Thread(
            target=self._kill_switch_monitor,
            name="kronos-paper-soak-kill-file-monitor",
            daemon=True,
        )
        self._kill_monitor_thread.start()
        try:
            self.audit_service.record(
                "A6",
                "paper_soak_started",
                {
                    "broker": self.broker_name,
                    "symbols": self.symbols,
                    "max_cycles": self.max_cycles,
                    "poll_seconds": self.poll_seconds,
                    "limits_digest": self.risk_gate.limits_digest,
                },
                run_id=self.run_id,
            )
            while not self._stop_event.is_set() and (
                self.max_cycles == 0 or self._cycle < self.max_cycles
            ):
                state = self.run_cycle()
                if self.max_cycles and self._cycle >= self.max_cycles:
                    break
                self._stop_event.wait(self.poll_seconds)
            return state
        finally:
            self._kill_monitor_stop.set()
            kill_monitor_alive = False
            if self._kill_monitor_thread is not None:
                self._kill_monitor_thread.join(timeout=1.0)
                kill_monitor_alive = self._kill_monitor_thread.is_alive()
            self.watchdog.stop(timeout=max(1.0, self.watchdog.check_interval_seconds * 2))
            if kill_monitor_alive:
                raise TimeoutError("Kill-switch file monitor did not stop in time")

    def run_cycle(self) -> dict[str, Any]:
        self._cycle += 1
        self._last_errors = []
        if self.watchdog.fired:
            self._last_errors.append("dead_man_watchdog_fired")
        else:
            self.watchdog.heartbeat()

        if self.kill_switch_file.exists() and not self._kill_fired:
            self._fire_kill_switch("operator_kill_switch_file")

        reconciliation_ok = not self.oms.reconciliation_halted
        if not self.oms.kill_switch_active and reconciliation_ok:
            try:
                reconciliation = self.oms.reconcile_once()
                reconciliation_ok = (
                    not reconciliation.divergences
                    and not self.oms.reconciliation_halted
                )
                if not reconciliation_ok:
                    self._last_errors.extend(reconciliation.divergences)
            except Exception as error:
                reconciliation_ok = False
                self._last_errors.append(
                    f"reconciliation: {type(error).__name__}: {error}"
                )
                LOGGER.exception("Paper-soak OMS reconciliation failed")

        can_evaluate = (
            not self.oms.kill_switch_active
            and reconciliation_ok
            and not self.oms.reconciliation_halted
            and not self.watchdog.fired
        )
        cycle_result: Mapping[str, Any] | None = None
        if can_evaluate and self.cycle_runner is not None:
            try:
                record_start = len(self.tca_tracker.records)
                cycle_result = self.cycle_runner(
                    cycle=self._cycle,
                    exit_supervisor=self.exit_supervisor,
                    tca_tracker=self.tca_tracker,
                )
                if cycle_result is not None and not isinstance(cycle_result, Mapping):
                    raise TypeError("cycle_runner must return a mapping or None")
                self._last_cycle = dict(cycle_result or {})
            except Exception as error:
                message = f"cycle: {type(error).__name__}: {error}"
                self._last_errors.append(message)
                self._last_cycle = {
                    "strategy_status": "cycle_failed",
                    "recent_signal_rejections": ["cycle_runner_error"],
                }
                LOGGER.exception("Paper-soak strategy cycle failed")
                self._fire_kill_switch("paper_soak_cycle_failure")
                record_start = len(self.tca_tracker.records)
        elif can_evaluate:
            record_start = len(self.tca_tracker.records)
            self._last_cycle = {
                "strategy_status": "monitor_only",
                "recent_signal_rejections": ["no_cycle_provider_configured"],
            }
        else:
            record_start = len(self.tca_tracker.records)
            self._last_cycle = {
                "strategy_status": "blocked",
                "recent_signal_rejections": [
                    "operator_kill_switch_active"
                    if self.oms.kill_switch_active
                    else "watchdog_fired"
                    if self.watchdog.fired
                    else "reconciliation_halted"
                ],
            }

        if not self.watchdog.fired:
            self.watchdog.heartbeat()
        new_tca_records = self.tca_tracker.records[record_start:]
        for record in new_tca_records:
            self.audit_service.record(
                "A6",
                "tca_recorded",
                asdict(record),
                run_id=self.run_id,
                decision_id=record.decision_id or None,
            )
        self.audit_service.record(
            "A6",
            "paper_soak_cycle",
            {
                "cycle": self._cycle,
                "strategy_status": self._last_cycle.get("strategy_status"),
                "reconciliation_halted": self.oms.reconciliation_halted,
                "kill_switch_active": self.oms.kill_switch_active,
                "errors": self._last_errors,
                "regime_label": self._last_cycle.get("regime_label"),
                "permutation_entropy": self._last_cycle.get(
                    "permutation_entropy"
                ),
                "recent_signal_rejections": self._last_cycle.get(
                    "recent_signal_rejections",
                    [],
                ),
                "market_bar": self._market_bar(),
                "pred_len": self._last_cycle.get("pred_len"),
                "alpha_forecast": self._last_cycle.get("alpha_forecast"),
                "feed_status": self._last_cycle.get("feed_status", []),
            },
            run_id=self.run_id,
        )
        audit_chain_verified = self.audit_service.verify_chain()
        if not audit_chain_verified:
            self._last_errors.append("audit_hash_chain_verification_failed")
            self._fire_kill_switch("paper_soak_audit_integrity_failure")
        state = _jsonable(self._build_state(audit_chain_verified))
        _write_json_atomically(self.state_file, state)
        return state

    def _market_bar(self) -> dict[str, Any] | None:
        bar = self._last_cycle.get("market_bar")
        if isinstance(bar, Mapping):
            return dict(bar)
        fields = ("symbol", "timestamp", "open", "high", "low", "close", "volume")
        direct_bar = {
            field: self._last_cycle[field]
            for field in fields
            if field in self._last_cycle
        }
        return direct_bar or None

    def _fire_kill_switch(self, reason: str) -> None:
        with self._control_lock:
            if self._kill_fired and self.oms.kill_switch_active:
                return
            self._kill_fired = True
            try:
                result = self.oms.global_kill_switch(reason=reason)
                self._kill_error = None
                payload: dict[str, Any] = {
                    "reason": reason,
                    "canceled_order_ids": result.canceled_order_ids,
                    "flattened_positions": result.flattened_positions,
                }
            except Exception as error:
                self._kill_error = f"{type(error).__name__}: {error}"
                payload = {"reason": reason, "error": self._kill_error}
                LOGGER.exception("Paper-soak kill switch failed")
            self.audit_service.record(
                "A6",
                "paper_soak_kill_switch",
                payload,
                run_id=self.run_id,
            )

    def _kill_switch_monitor(self) -> None:
        monitor_interval = max(0.05, min(0.25, self.poll_seconds))
        while not self._kill_monitor_stop.wait(monitor_interval):
            if self.kill_switch_file.exists() and not self._kill_fired:
                try:
                    self._fire_kill_switch("operator_kill_switch_file")
                except Exception:
                    LOGGER.exception("Kill-switch file monitor action failed")

    def _build_state(self, audit_chain_verified: bool) -> dict[str, Any]:
        now_monotonic = time.monotonic()
        heartbeat_age = max(
            0.0,
            now_monotonic - self.watchdog.last_heartbeat_monotonic,
        )
        unknown_orders = [
            order
            for order in self.oms.orders
            if order.state is OrderState.UNKNOWN
        ]
        active_orders = [
            order
            for order in self.oms.orders
            if order.state in ACTIVE_ORDER_STATES
        ]
        tca_metrics = self.tca_tracker.aggregate_metrics()
        market_state = {
            "regime_label": self._last_cycle.get("regime_label", "ELEVATED"),
            "permutation_entropy": self._last_cycle.get("permutation_entropy"),
            "regime_permission_multiplier": self._last_cycle.get(
                "regime_permission_multiplier"
            ),
            "pred_len": self._last_cycle.get("pred_len"),
            "alpha_forecast": self._last_cycle.get("alpha_forecast"),
            "recent_signal_rejections": self._last_cycle.get(
                "recent_signal_rejections",
                [],
            ),
            "feed_status": self._last_cycle.get("feed_status", []),
        }
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "cycle": self._cycle,
            "status": self._last_cycle.get("strategy_status", "running"),
            "broker": self.broker_name,
            "symbols": self.symbols,
            "system_health": {
                "watchdog": {
                    "status": (
                        "fired"
                        if self.watchdog.fired
                        else "healthy"
                        if heartbeat_age <= self.watchdog.timeout_seconds
                        else "stale"
                    ),
                    "fired": self.watchdog.fired,
                    "last_heartbeat_monotonic": self.watchdog.last_heartbeat_monotonic,
                    "heartbeat_age_seconds": heartbeat_age,
                    "timeout_seconds": self.watchdog.timeout_seconds,
                    "last_error": self.watchdog.last_error,
                },
                "reconciliation_halted": self.oms.reconciliation_halted,
                "reconciliation_halt_reason": self.oms.reconciliation_halt_reason,
                "limits_digest": self.risk_gate.limits_digest,
                "audit_chain_verified": audit_chain_verified,
                "kill_switch_active": self.oms.kill_switch_active,
                "kill_switch_reason": self.oms.kill_switch_reason,
                "kill_switch_error": self._kill_error,
                "errors": self._last_errors,
            },
            "market_alpha": market_state,
            "market_bar": self._market_bar(),
            "positions": self.oms.positions,
            "active_orders": active_orders,
            "unknown_orders": unknown_orders,
            "unknown_exposure_units": self.oms.worst_case_exposure_units,
            "tca_metrics": tca_metrics,
        }


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a supervised paper-soak cycle loop."
    )
    parser.add_argument(
        "--broker",
        choices=("mock", "oanda_practice", "binance_testnet"),
        default="mock",
    )
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
    parser.add_argument("--kill-switch-file", type=Path, default=DEFAULT_KILL_SWITCH_FILE)
    parser.add_argument("--audit-file", type=Path, default=DEFAULT_AUDIT_FILE)
    parser.add_argument(
        "--cycle-provider",
        help="Optional custom strategy factory as module:callable",
    )
    parser.add_argument(
        "--cycle-mode",
        choices=("monitor", "historical", "live"),
        default="monitor",
        help="Built-in cycle mode; a custom --cycle-provider takes precedence only in monitor mode",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Optional historical OHLCV CSV for --cycle-mode historical",
    )
    parser.add_argument(
        "--market-feed",
        choices=("oanda_practice", "binance_testnet"),
        help="Live candle source (defaults to the selected non-mock broker)",
    )
    parser.add_argument("--timeframe", default="1m")
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--pred-len", type=int, default=1)
    parser.add_argument("--n-paths", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spread-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    parser.add_argument("--max-slippage-bps", type=float, default=5.0)
    parser.add_argument("--max-spread-bps", type=float, default=10.0)
    parser.add_argument("--commission-per-unit", type=float, default=0.005)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default="NeoQuasar/Kronos-small")
    parser.add_argument(
        "--tokenizer",
        default="NeoQuasar/Kronos-Tokenizer-base",
    )
    parser.add_argument(
        "--risk-secret-env",
        default="KRONOS_RISK_HMAC_KEY",
        help="Environment variable containing the A4 HMAC secret",
    )
    parser.add_argument(
        "--allow-ephemeral-key",
        action="store_true",
        help="Explicitly allow a random in-memory key for this non-persistent soak session",
    )
    return parser.parse_args(argv)


def _load_risk_secret(
    environment_variable: str = "KRONOS_RISK_HMAC_KEY",
    *,
    allow_ephemeral_key: bool = False,
) -> bytes:
    secret = os.environ.get(environment_variable)
    if secret is None:
        if allow_ephemeral_key:
            LOGGER.warning(
                "%s is unset; using an ephemeral key for this explicitly authorized run",
                environment_variable,
            )
            return secrets.token_bytes(32)
        raise ValueError(
            f"{environment_variable} is required; set it to a secret of at least "
            "32 bytes or explicitly pass --allow-ephemeral-key."
        )
    secret_bytes = secret.encode("utf-8")
    if len(secret_bytes) < 32:
        raise ValueError(f"{environment_variable} must contain at least 32 bytes")
    return secret_bytes


def _load_cycle_provider(
    provider_path: str | None,
    *,
    oms: OrderManagementSystem,
    risk_gate: RiskGate,
    audit_service: AuditService,
    symbols: tuple[str, ...],
) -> CycleRunner | None:
    if provider_path is None:
        return None
    module_name, separator, attribute_name = provider_path.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError("--cycle-provider must use module:callable syntax")
    factory = getattr(importlib.import_module(module_name), attribute_name)
    if not callable(factory):
        raise TypeError("Configured cycle provider factory is not callable")
    provider = factory(
        oms=oms,
        risk_gate=risk_gate,
        audit_service=audit_service,
        symbols=symbols,
    )
    if not callable(provider):
        raise TypeError("Cycle provider factory must return a callable")
    return provider


def _build_live_forecaster(args: argparse.Namespace) -> KronosForecaster:
    from model import Kronos, KronosTokenizer
    from run_replay import _load_pretrained_component, _resolve_device

    tokenizer = _load_pretrained_component(
        KronosTokenizer,
        args.tokenizer,
        "tokenizer",
    )
    model = _load_pretrained_component(Kronos, args.model, "model")
    return KronosForecaster(
        model=model,
        tokenizer=tokenizer,
        device=_resolve_device(args.device),
        max_context=512,
        n_paths=args.n_paths,
        seed=args.seed,
        model_identifier=args.model,
        tokenizer_identifier=args.tokenizer,
    )


def build_supervisor(args: argparse.Namespace) -> PaperSoakSupervisor:
    secret = _load_risk_secret(
        args.risk_secret_env,
        allow_ephemeral_key=args.allow_ephemeral_key,
    )
    symbols = tuple(item.strip() for item in args.symbols.split(",") if item.strip())
    if not symbols:
        raise ValueError("--symbols must contain at least one instrument")
    risk_gate = RiskGate(
        secret,
        limits=RiskLimits(
            min_risk_pct=0.0025,
            max_risk_pct=0.005,
            daily_loss_limit_pct=0.015,
            max_drawdown_pct=0.04,
        ),
    )
    if args.broker == "mock":
        broker = MockBroker()
    elif args.broker == "oanda_practice":
        if any(symbol not in {"EUR/USD", "XAU/USD"} for symbol in symbols):
            raise ValueError("OANDA practice supports only EUR/USD and XAU/USD")
        broker = OandaPracticeBrokerAdapter()
    else:
        if any(symbol != "BTC/USDT" for symbol in symbols):
            raise ValueError("Binance testnet supports only BTC/USDT; set --symbols BTC/USDT")
        broker = BinanceTestnetBrokerAdapter()
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    audit_service = AuditService(args.audit_file)
    try:
        if args.cycle_provider is not None:
            if args.cycle_mode != "monitor":
                raise ValueError(
                    "--cycle-provider cannot be combined with a non-monitor --cycle-mode"
                )
            cycle_runner = _load_cycle_provider(
                args.cycle_provider,
                oms=oms,
                risk_gate=risk_gate,
                audit_service=audit_service,
                symbols=symbols,
            )
        elif args.cycle_mode == "historical":
            cycle_runner = get_soak_cycle_provider(
                oms=oms,
                risk_gate=risk_gate,
                audit_service=audit_service,
                symbols=symbols,
                data_source=args.data,
                seed=args.seed,
                pred_len=args.pred_len,
            )
        elif args.cycle_mode == "live":
            feed_name = args.market_feed or (
                "binance_testnet"
                if args.broker == "binance_testnet"
                else "oanda_practice"
            )
            cycle_runner = get_live_cycle_provider(
                oms=oms,
                risk_gate=risk_gate,
                audit_service=audit_service,
                symbols=symbols,
                forecaster=_build_live_forecaster(args),
                market_feed=feed_name,
                timeframe=args.timeframe,
                lookback=args.lookback,
                pred_len=args.pred_len,
                seed=args.seed,
                spread_bps=args.spread_bps,
                slippage_bps=args.slippage_bps,
                max_slippage_bps=args.max_slippage_bps,
                max_spread_bps=args.max_spread_bps,
                commission_per_unit=args.commission_per_unit,
            )
        else:
            cycle_runner = None
        return PaperSoakSupervisor(
            oms=oms,
            risk_gate=risk_gate,
            audit_service=audit_service,
            symbols=symbols,
            broker_name=args.broker,
            cycle_runner=cycle_runner,
            max_cycles=args.max_cycles,
            poll_seconds=args.poll_seconds,
            state_file=args.state_file,
            kill_switch_file=args.kill_switch_file,
            exit_supervisor=ExitSupervisor(max_hold_bars=120),
        )
    except Exception:
        oms.shutdown()
        raise


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    supervisor: PaperSoakSupervisor | None = None
    try:
        supervisor = build_supervisor(args)
        if supervisor.cycle_runner is None:
            print(
                "No --cycle-provider configured: running monitor-only; "
                "no entries will be generated.",
                file=sys.stderr,
            )
        supervisor.run()
        return 0
    except KeyboardInterrupt:
        if supervisor is not None:
            supervisor.stop()
        return 130
    except Exception as error:
        print(f"Paper-soak startup or run failed: {error}", file=sys.stderr)
        return 1
    finally:
        if supervisor is not None:
            supervisor.watchdog.stop(timeout=2.0)
            supervisor.oms.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
