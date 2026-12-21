"""Historical bar-by-bar replay for the A1-A6 trading pipeline."""

from __future__ import annotations

import math
import hashlib
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from services.agents.macro_agent import MacroAgent, MacroAssessment
from services.agents.trigger_agent import (
    TriggerDecision,
    evaluate_trade_setup,
    quantize_trade_proposal,
)
from services.audit.audit_service import AuditService
from services.execution.brokers import (
    BinanceTestnetKlineFeed,
    OandaPracticeCandleFeed,
)
from services.execution.oms import (
    ACTIVE_ORDER_STATES,
    MockBroker,
    OrderManagementSystem,
    OrderState,
)
from services.execution.exit_supervisor import (
    ExitOrder,
    ExitSupervisor,
    ManagedPosition,
)
from services.execution.fill_model import FillModel
from services.forecaster_service import seed_generators
from services.instruments import price_is_tick_aligned, quantize_price
from services.gates.session_calendar import fx_day
from services.risk.risk_gate import EventBlackout, RiskContext, RiskGate
from services.tca import TCATracker, TradeTCARecord


TIMESTAMP_COLUMNS = ("timestamps", "timestamp", "datetime", "date")
FEATURE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
LIVE_TIMEFRAMES = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}


def _utc_datetime(value: Any) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def _utc_timestamp(value: datetime | str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def load_market_data(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load one replay dataset from a CSV or copy an in-memory frame."""
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Replay data file does not exist: {path}")
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Replay input must be a CSV file: {path}")
        frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Replay dataset cannot be empty")

    timestamp_column = next(
        (column for column in TIMESTAMP_COLUMNS if column in frame.columns),
        None,
    )
    if timestamp_column is not None:
        timestamps = pd.to_datetime(frame.pop(timestamp_column), errors="raise", utc=True)
    elif isinstance(frame.index, pd.DatetimeIndex):
        timestamps = pd.to_datetime(frame.index, errors="raise", utc=True)
    else:
        raise ValueError(
            "Replay data must have a datetime index or one of "
            f"{TIMESTAMP_COLUMNS} columns"
        )
    if pd.isna(timestamps).any():
        raise ValueError("Replay timestamps cannot contain missing values")
    frame.index = pd.DatetimeIndex(timestamps, name="timestamps")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Replay timestamps must be unique")

    missing = set(FEATURE_COLUMNS[:5]).difference(frame.columns)
    if missing:
        raise ValueError(f"Replay dataset is missing columns: {sorted(missing)}")
    if "amount" not in frame.columns:
        frame["amount"] = 0.0
    for column in FEATURE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    values = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Replay OHLCV features must contain only finite numbers")
    if (frame.loc[:, ["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Replay OHLC prices must be positive")
    if (frame["volume"] < 0).any() or (frame["amount"] < 0).any():
        raise ValueError("Replay volume and amount cannot be negative")
    if (frame["high"] < frame[["open", "close"]].max(axis=1)).any():
        raise ValueError("Each replay high must be >= open and close")
    if (frame["low"] > frame[["open", "close"]].min(axis=1)).any():
        raise ValueError("Each replay low must be <= open and close")
    return frame.loc[:, FEATURE_COLUMNS]


def _synthetic_soak_bars(
    symbol: str,
    *,
    seed: int,
    rows: int = 512,
) -> pd.DataFrame:
    symbol_seed = seed + sum(ord(character) for character in symbol)
    rng = np.random.default_rng(symbol_seed)
    base_price = (
        60_000.0
        if symbol == "BTC/USDT"
        else 2_000.0
        if symbol == "XAU/USD"
        else 1.1
        if symbol == "EUR/USD"
        else 100.0
    )
    returns = rng.normal(0.00005, 0.0015, rows)
    close = base_price * np.exp(np.cumsum(returns))
    open_price = np.concatenate(([base_price], close[:-1]))
    wick = np.maximum(0.0001, np.abs(close - open_price) * 0.25)
    timestamps = pd.date_range(
        "2020-01-02",
        periods=rows,
        freq="min",
        tz="UTC",
    )
    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": open_price,
            "high": np.maximum(open_price, close) + wick,
            "low": np.minimum(open_price, close) - wick,
            "close": close,
            "volume": rng.integers(1_000, 10_000, size=rows),
        }
    )


def get_soak_cycle_provider(
    *,
    oms: OrderManagementSystem,
    risk_gate: RiskGate,
    audit_service: AuditService,
    symbols: Iterable[str],
    data_source: str | Path | pd.DataFrame | Mapping[
        str, str | Path | pd.DataFrame
    ] | None = None,
    seed: int = 42,
    pred_len: int = 1,
) -> Callable[..., dict[str, Any]]:
    """Build a deterministic, looping historical/mock paper-soak bar provider.

    The returned cycle function emits one completed bar per selected symbol in
    round-robin order. It never uses future bars to synthesize an alpha forecast
    and does not submit orders; a strategy provider can layer signal logic on
    these market-only observations.
    """
    if not isinstance(oms, OrderManagementSystem):
        raise TypeError("oms must be an OrderManagementSystem")
    if not isinstance(risk_gate, RiskGate) or oms.risk_gate is not risk_gate:
        raise TypeError("oms must use the supplied risk_gate")
    if not isinstance(audit_service, AuditService):
        raise TypeError("audit_service must be an AuditService")
    active_symbols = tuple(symbol.strip() for symbol in symbols)
    if (
        not active_symbols
        or any(not symbol for symbol in active_symbols)
        or len(set(active_symbols)) != len(active_symbols)
    ):
        raise ValueError("symbols must contain unique, non-empty instrument names")
    for symbol in active_symbols:
        spec = risk_gate.get_instrument_spec(symbol)
        if spec is None:
            raise ValueError(f"Soak symbol {symbol!r} is not approved by RiskGate")
        if spec.settlement_mode != "T+0":
            raise ValueError(f"Soak symbol {symbol!r} is not eligible for intraday use")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(pred_len, bool) or not isinstance(pred_len, int) or pred_len < 1:
        raise ValueError("pred_len must be a positive integer")

    data_by_symbol: dict[str, pd.DataFrame] = {}
    source_by_symbol: dict[str, str] = {}
    if data_source is None:
        project_root = Path(__file__).resolve().parents[2]
        repository_root = project_root.parent
        defaults = (
            project_root / "data" / "historical_prices.csv",
            repository_root / "data" / "historical_prices.csv",
        )
        historical_path = next((path for path in defaults if path.is_file()), None)
        if historical_path is not None:
            historical = load_market_data(historical_path)
            for symbol in active_symbols:
                data_by_symbol[symbol] = historical.copy()
                source_by_symbol[symbol] = str(historical_path)
        else:
            for symbol in active_symbols:
                data_by_symbol[symbol] = load_market_data(
                    _synthetic_soak_bars(symbol, seed=seed)
                )
                source_by_symbol[symbol] = "deterministic_synthetic"
    elif isinstance(data_source, Mapping):
        missing_symbols = set(active_symbols).difference(data_source)
        if missing_symbols:
            raise ValueError(
                f"data_source is missing symbols: {sorted(missing_symbols)}"
            )
        for symbol in active_symbols:
            data_by_symbol[symbol] = load_market_data(data_source[symbol])
            source_by_symbol[symbol] = "injected_mock"
    else:
        loaded = load_market_data(data_source)
        source_name = (
            str(Path(data_source).resolve())
            if isinstance(data_source, (str, Path))
            else "injected_mock"
        )
        for symbol in active_symbols:
            data_by_symbol[symbol] = loaded.copy()
            source_by_symbol[symbol] = source_name

    regime_agents = {
        symbol: MacroAgent(lambda prompt, text: {})
        for symbol in active_symbols
    }
    last_processed_index = {symbol: -1 for symbol in active_symbols}

    def provide_cycle(
        *,
        cycle: int,
        exit_supervisor: ExitSupervisor,
        tca_tracker: TCATracker,
    ) -> dict[str, Any]:
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 1:
            raise ValueError("cycle must be a positive integer")
        if not isinstance(exit_supervisor, ExitSupervisor):
            raise TypeError("exit_supervisor must be an ExitSupervisor")
        if not isinstance(tca_tracker, TCATracker):
            raise TypeError("tca_tracker must be a TCATracker")
        symbol_index = (cycle - 1) % len(active_symbols)
        symbol = active_symbols[symbol_index]
        bars = data_by_symbol[symbol]
        bar_index = ((cycle - 1) // len(active_symbols)) % len(bars)
        if bar_index < last_processed_index[symbol]:
            regime_agents[symbol].reset_regime()
            last_processed_index[symbol] = -1
        snapshot = regime_agents[symbol].current_regime_snapshot
        if bar_index > last_processed_index[symbol]:
            for close in bars["close"].iloc[
                last_processed_index[symbol] + 1 : bar_index + 1
            ]:
                snapshot = regime_agents[symbol].update_regime(float(close))
            last_processed_index[symbol] = bar_index

        row = bars.iloc[bar_index]
        timestamp = bars.index[bar_index].isoformat()
        bar = {
            "symbol": symbol,
            "timestamp": timestamp,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
        return {
            "strategy_status": "historical_mock_data_only",
            "data_source": source_by_symbol[symbol],
            "cycle": cycle,
            **bar,
            "market_bar": bar,
            "pred_len": pred_len,
            "alpha_forecast": None,
            "regime_label": snapshot.regime_label,
            "permutation_entropy": snapshot.permutation_entropy,
            "regime_permission_multiplier": (
                snapshot.regime_permission_multiplier
            ),
            "recent_signal_rejections": ["no_alpha_forecast_configured"],
        }

    return provide_cycle


@dataclass
class _LiveManagedTrade:
    symbol: str
    decision_id: str
    managed: ManagedPosition
    entry_timestamp: pd.Timestamp
    decision_price: float
    expected_fill_price: float
    average_fill_price: float
    units: float


class LiveCycleProvider:
    """Closed-candle strategy provider for paper and broker test environments."""

    def __init__(
        self,
        *,
        oms: OrderManagementSystem,
        risk_gate: RiskGate,
        audit_service: AuditService,
        symbols: Iterable[str],
        feed: Any,
        forecaster: Any,
        timeframe: str = "1m",
        lookback: int = 400,
        pred_len: int = 1,
        seed: int = 42,
        initial_equity: float = 100_000.0,
        risk_pct: float = 0.0025,
        contract_value: float = 1.0,
        max_staleness_seconds: float = 120.0,
        spread_bps: float = 1.0,
        commission_per_unit: float = 0.005,
        slippage_bps: float = 1.0,
        max_slippage_bps: float = 5.0,
        max_spread_bps: float = 10.0,
        market_spread_normal: bool = True,
        minimum_risk_reward: float = 1.5,
        trigger_evaluator: TriggerEvaluator = evaluate_trade_setup,
        macro_events_provider: MacroEventsProvider | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        if not isinstance(oms, OrderManagementSystem):
            raise TypeError("oms must be an OrderManagementSystem")
        if not isinstance(risk_gate, RiskGate) or oms.risk_gate is not risk_gate:
            raise TypeError("oms must use the supplied risk_gate")
        if not isinstance(audit_service, AuditService):
            raise TypeError("audit_service must be an AuditService")
        active_symbols = tuple(symbol.strip() for symbol in symbols)
        if (
            not active_symbols
            or any(not symbol for symbol in active_symbols)
            or len(set(active_symbols)) != len(active_symbols)
        ):
            raise ValueError("symbols must contain unique, non-empty instrument names")
        for symbol in active_symbols:
            spec = risk_gate.get_instrument_spec(symbol)
            if spec is None or spec.settlement_mode != "T+0":
                raise ValueError(f"Soak symbol {symbol!r} is not approved for intraday use")
        if not callable(getattr(feed, "fetch_closed_bars", None)) and not callable(feed):
            raise TypeError("feed must be callable or implement fetch_closed_bars")
        if not callable(getattr(forecaster, "forecast", None)):
            raise TypeError("forecaster must implement forecast")
        if not callable(trigger_evaluator) or not callable(clock):
            raise TypeError("trigger_evaluator and clock must be callable")
        if not isinstance(timeframe, str) or timeframe.lower() not in LIVE_TIMEFRAMES:
            raise ValueError("Unsupported candle timeframe")
        for name, value in (
            ("initial_equity", initial_equity),
            ("risk_pct", risk_pct),
            ("contract_value", contract_value),
            ("max_staleness_seconds", max_staleness_seconds),
            ("minimum_risk_reward", minimum_risk_reward),
            ("max_slippage_bps", max_slippage_bps),
            ("max_spread_bps", max_spread_bps),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name, value in (
            ("spread_bps", spread_bps),
            ("commission_per_unit", commission_per_unit),
            ("slippage_bps", slippage_bps),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (
            isinstance(lookback, bool)
            or not isinstance(lookback, int)
            or lookback < 1
            or isinstance(pred_len, bool)
            or not isinstance(pred_len, int)
            or pred_len < 1
        ):
            raise ValueError("lookback and pred_len must be positive integers")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(market_spread_normal, bool):
            raise ValueError("market_spread_normal must be boolean")
        if macro_events_provider is not None and not callable(macro_events_provider):
            raise TypeError("macro_events_provider must be callable")

        self.oms = oms
        self.risk_gate = risk_gate
        self.audit = audit_service
        self.symbols = active_symbols
        self.feed = feed
        self.forecaster = forecaster
        self.timeframe = timeframe.lower()
        self.interval = pd.Timedelta(LIVE_TIMEFRAMES[self.timeframe])
        self.lookback = lookback
        self.pred_len = pred_len
        self.seed = seed
        self.equity = float(initial_equity)
        self.peak_equity = float(initial_equity)
        self.risk_pct = risk_pct
        self.contract_value = contract_value
        self.max_staleness_seconds = max_staleness_seconds
        self.spread_bps = spread_bps
        self.commission = commission_per_unit
        self.slippage_bps = slippage_bps
        self.max_slippage_bps = max_slippage_bps
        self.max_spread_bps = max_spread_bps
        self.market_spread_normal = market_spread_normal
        self.minimum_risk_reward = minimum_risk_reward
        self.trigger_evaluator = trigger_evaluator
        self.macro_events_provider = macro_events_provider
        self.clock = clock
        self.run_id = uuid.uuid4().hex
        self.buffers: dict[str, pd.DataFrame] = {
            symbol: pd.DataFrame() for symbol in active_symbols
        }
        self.last_processed: dict[str, pd.Timestamp | None] = {
            symbol: None for symbol in active_symbols
        }
        self.regimes = {
            symbol: MacroAgent(lambda prompt, text: {})
            for symbol in active_symbols
        }
        self.active_trades: dict[str, _LiveManagedTrade] = {}
        self.daily_pnl: dict[Any, float] = {}
        self.order_times: deque[datetime] = deque()

    def __call__(
        self,
        *,
        cycle: int,
        exit_supervisor: ExitSupervisor,
        tca_tracker: TCATracker,
    ) -> dict[str, Any]:
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 1:
            raise ValueError("cycle must be a positive integer")
        if not isinstance(exit_supervisor, ExitSupervisor):
            raise TypeError("exit_supervisor must be an ExitSupervisor")
        if not isinstance(tca_tracker, TCATracker):
            raise TypeError("tca_tracker must be a TCATracker")
        now = _utc_datetime(self.clock())
        statuses: list[dict[str, Any]] = []
        latest_result: dict[str, Any] | None = None
        for symbol in self.symbols:
            try:
                raw_bars = self._fetch_bars(symbol, now)
                bars = self._normalize_bars(raw_bars, now)
            except Exception as error:
                statuses.append(
                    {
                        "symbol": symbol,
                        "status": "market_feed_error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            if bars.empty:
                statuses.append({"symbol": symbol, "status": "waiting_for_closed_bar"})
                continue
            merged = pd.concat((self.buffers[symbol], bars))
            merged = merged.loc[~merged.index.duplicated(keep="last")].sort_index()
            merged = merged.tail(max(self.lookback + 8, 16))
            self.buffers[symbol] = merged
            newest = pd.Timestamp(merged.index[-1])
            candle_age = (
                now - (newest.to_pydatetime() + self.interval.to_pytimedelta())
            ).total_seconds()
            if newest.to_pydatetime() > now or candle_age > self.max_staleness_seconds:
                statuses.append(
                    {
                        "symbol": symbol,
                        "status": "stale_market_data",
                        "timestamp": newest.isoformat(),
                        "age_seconds": max(0.0, candle_age),
                    }
                )
                continue
            last_seen = self.last_processed[symbol]
            if last_seen is None:
                self.regimes[symbol].reset_regime()
                for close in merged["close"].to_numpy(dtype=float):
                    self.regimes[symbol].update_regime(float(close))
                new_timestamps = [newest]
            else:
                new_timestamps = [
                    pd.Timestamp(timestamp)
                    for timestamp in merged.index
                    if pd.Timestamp(timestamp) > last_seen
                ]
            if not new_timestamps:
                statuses.append(
                    {
                        "symbol": symbol,
                        "status": "waiting_for_new_closed_bar",
                        "timestamp": newest.isoformat(),
                    }
                )
                continue
            gap_detected = False
            if last_seen is not None:
                previous = last_seen
                for timestamp in new_timestamps:
                    if timestamp - previous > self.interval * 1.5:
                        gap_detected = True
                    previous = timestamp
            for timestamp in new_timestamps:
                bar = merged.loc[timestamp]
                snapshot = (
                    self.regimes[symbol].current_regime_snapshot
                    if last_seen is None and timestamp == newest
                    else self.regimes[symbol].update_regime(
                        float(bar["close"])
                    )
                )
                result = self._process_bar(
                    symbol=symbol,
                    timestamp=timestamp,
                    bar=bar,
                    bars=merged.loc[:timestamp],
                    snapshot=snapshot,
                    now=now,
                    cycle=cycle,
                    evaluate_entry=(
                        timestamp == newest
                        and len(merged.loc[:timestamp]) >= self.lookback
                        and not gap_detected
                    ),
                    exit_supervisor=exit_supervisor,
                    tca_tracker=tca_tracker,
                )
                if gap_detected and timestamp == newest:
                    result["strategy_status"] = "market_data_gap"
                    result["recent_signal_rejections"].append(
                        "market_data_gap"
                    )
                latest_result = result
            self.last_processed[symbol] = newest
            if latest_result is not None and latest_result.get("symbol") == symbol:
                statuses.append(
                    {
                        "symbol": symbol,
                        "status": (
                            "market_data_gap"
                            if gap_detected
                            else latest_result["strategy_status"]
                        ),
                        "timestamp": newest.isoformat(),
                    }
                )
        if latest_result is None:
            return {
                "strategy_status": (
                    statuses[-1]["status"] if statuses else "waiting_for_closed_bar"
                ),
                "data_source": type(self.feed).__name__,
                "cycle": cycle,
                "feed_status": statuses,
                "recent_signal_rejections": [
                    status["status"]
                    for status in statuses
                    if status["status"] in {
                        "market_feed_error",
                        "stale_market_data",
                        "market_data_gap",
                    }
                ],
                "pred_len": self.pred_len,
            }
        latest_result["feed_status"] = statuses
        latest_result["cycle"] = cycle
        return latest_result

    def _fetch_bars(self, symbol: str, now: datetime) -> pd.DataFrame:
        fetcher = getattr(self.feed, "fetch_closed_bars", None)
        if callable(fetcher):
            return fetcher(
                symbol,
                self.timeframe,
                max(self.lookback + 8, 16),
                now=now,
            )
        return self.feed(
            symbol=symbol,
            timeframe=self.timeframe,
            limit=max(self.lookback + 8, 16),
            now=now,
        )

    @staticmethod
    def _normalize_bars(raw_bars: Any, now: datetime) -> pd.DataFrame:
        if not isinstance(raw_bars, pd.DataFrame):
            raise TypeError("Market feed must return a pandas DataFrame")
        if raw_bars.empty:
            return pd.DataFrame()
        frame = raw_bars.copy()
        if "complete" in frame.columns:
            complete = frame["complete"]
            if not complete.map(
                lambda value: isinstance(value, (bool, np.bool_))
            ).all():
                raise ValueError("complete values must be booleans")
            frame = frame.loc[complete]
            frame = frame.drop(columns=["complete"])
        if "close_time" in frame.columns:
            close_times = pd.to_datetime(frame["close_time"], utc=True, errors="raise")
            frame = frame.loc[close_times <= pd.Timestamp(now)].drop(
                columns=["close_time"]
            )
        if frame.empty:
            return pd.DataFrame()
        bars = load_market_data(frame)
        bars["amount"] = bars["volume"] * bars["close"]
        return bars

    def _process_bar(
        self,
        *,
        symbol: str,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        bars: pd.DataFrame,
        snapshot: Any,
        now: datetime,
        cycle: int,
        evaluate_entry: bool,
        exit_supervisor: ExitSupervisor,
        tca_tracker: TCATracker,
    ) -> dict[str, Any]:
        rejection_reasons: list[str] = []
        active = self.active_trades.get(symbol)
        if active is not None:
            broker_position = next(
                (item for item in self.oms.positions if item.symbol == symbol),
                None,
            )
            if broker_position is None:
                self._record_live_close(
                    active=active,
                    timestamp=timestamp,
                    bar=bar,
                    bars=bars,
                    exit_price=float(bar["close"]),
                    exit_reason="BROKER_PROTECTIVE_EXIT",
                    tca_tracker=tca_tracker,
                )
            else:
                actions = exit_supervisor.on_bar(
                    active.managed,
                    bar,
                    recent_bars=bars.tail(20),
                    fee_per_side_per_unit=self.commission,
                )
                if actions:
                    action = actions[-1]
                    exit_price = (
                        action.collar_low
                        if action.side == "sell"
                        else action.collar_high
                    )
                    reason = action.reason
                    if not action.is_final:
                        exit_supervisor.force_close(
                            active.managed,
                            float(bar["close"]),
                        )
                        exit_price = float(bar["close"])
                        reason = f"{action.reason}_FULL_FLATTEN"
                    self.oms.flatten_position(broker_position)
                    self.oms.reconcile_once()
                    if any(
                        position.symbol == symbol
                        for position in self.oms.positions
                    ):
                        raise RuntimeError(
                            f"OMS flatten left a broker position open for {symbol}"
                        )
                    self._record_live_close(
                        active=active,
                        timestamp=timestamp,
                        bar=bar,
                        bars=bars,
                        exit_price=exit_price,
                        exit_reason=reason,
                        tca_tracker=tca_tracker,
                    )
        macro = MacroAssessment(
            event_type="None",
            expected_impact=0.0,
            confidence=1.0,
            blackout_active=self.regimes[symbol].is_blackout_active(now),
            scheduled_at=None,
            blackout_start=None,
            blackout_end=None,
        )
        events = (
            self.macro_events_provider(now, bars.copy())
            if self.macro_events_provider is not None
            else ()
        )
        assessments = self.regimes[symbol].ingest(events, now=now)
        if assessments:
            macro = assessments[-1]
        macro = replace(
            macro,
            permutation_entropy=snapshot.permutation_entropy,
            regime_label=snapshot.regime_label,
            regime_permission_multiplier=snapshot.regime_permission_multiplier,
        )
        lookback_ready = len(bars) >= self.lookback
        if not lookback_ready:
            rejection_reasons.append("insufficient_lookback")
        decision_id = f"{self.run_id}:{symbol}:{timestamp.isoformat()}"
        self.audit.record(
            "A2",
            "paper_macro_assessment",
            macro,
            run_id=self.run_id,
            decision_id=decision_id,
            timestamp=timestamp,
        )
        alpha_forecast: dict[str, Any] | None = None
        if evaluate_entry:
            if active is not None and symbol in self.active_trades:
                rejection_reasons.append("position_already_open")
            elif any(
                order.symbol == symbol and order.state in ACTIVE_ORDER_STATES
                for order in self.oms.orders
            ):
                rejection_reasons.append("active_order_exists")
            elif any(position.symbol == symbol for position in self.oms.worst_case_positions):
                rejection_reasons.append("unmanaged_existing_position")
            else:
                history = bars.tail(self.lookback)
                future_index = pd.date_range(
                    start=timestamp + self.interval,
                    periods=self.pred_len,
                    freq=self.interval,
                )
                if callable(getattr(self.forecaster, "set_seed", None)):
                    self.forecaster.set_seed((self.seed + cycle) % (2**32))
                forecast = self.forecaster.forecast(
                    bars_df=history.copy(),
                    x_ts=pd.Series(history.index, index=history.index, name="timestamps"),
                    y_ts=pd.Series(
                        future_index,
                        index=future_index,
                        name="timestamps",
                    ),
                    pred_len=self.pred_len,
                )
                alpha_forecast = summarize_forecast_for_audit(
                    forecast,
                    future_index,
                    fallback_price=float(history["close"].iloc[-1]),
                )
                self.audit.record(
                    "A1",
                    "paper_forecast",
                    alpha_forecast,
                    run_id=self.run_id,
                    decision_id=decision_id,
                    timestamp=timestamp,
                )
                trigger_options = {
                    "spread": (
                        float(history["close"].iloc[-1])
                        * self.spread_bps
                        / 10_000.0
                    ),
                    "commission": self.commission,
                    "slippage": (
                        float(history["close"].iloc[-1])
                        * self.slippage_bps
                        / 10_000.0
                    ),
                    "market_spread_normal": self.market_spread_normal,
                    "max_spread": (
                        float(history["close"].iloc[-1])
                        * self.max_spread_bps
                        / 10_000.0
                    ),
                    "minimum_risk_reward": self.minimum_risk_reward,
                    "instrument_spec": self.risk_gate.get_instrument_spec(symbol),
                    "pred_len": self.pred_len,
                }
                trigger = self.trigger_evaluator(
                    forecast,
                    macro,
                    history,
                    **trigger_options,
                )
                self.audit.record(
                    "A3",
                    "paper_trigger_decision",
                    trigger,
                    run_id=self.run_id,
                    decision_id=decision_id,
                    timestamp=timestamp,
                )
                if not trigger.approved or trigger.proposal is None:
                    rejection_reasons.extend(trigger.rejection_reasons)
                else:
                    proposal = quantize_trade_proposal(
                        trigger.proposal,
                        self.risk_gate.get_instrument_spec(symbol),
                        minimum_risk_reward=self.minimum_risk_reward,
                    )
                    reconciliation = self.oms.reconcile_once()
                    if (
                        not reconciliation.positions_match
                        or not reconciliation.orders_match
                        or reconciliation.divergences
                        or self.oms.reconciliation_halted
                    ):
                        rejection_reasons.append("oms_reconciliation_not_clean")
                        self.audit.record(
                            "A4",
                            "paper_risk_veto",
                            {"rejection_reasons": ["oms_reconciliation_not_clean"]},
                            run_id=self.run_id,
                            decision_id=decision_id,
                            timestamp=timestamp,
                        )
                        risk_decision = None
                    else:
                        risk_context = self._risk_context(
                            bars=history,
                            now=now,
                            timestamp=timestamp,
                            blackout_active=macro.blackout_active,
                        )
                        risk_decision = self.risk_gate.evaluate(
                            proposal,
                            risk_context,
                            decision_id=decision_id,
                            symbol=symbol,
                            risk_pct=self.risk_pct,
                            contract_value=self.contract_value,
                            max_slippage=(
                                float(history["close"].iloc[-1])
                                * self.max_slippage_bps
                                / 10_000.0
                            ),
                        )
                    if risk_decision is not None:
                        self.audit.record(
                            "A4",
                            "paper_risk_approval" if risk_decision.approved else "paper_risk_veto",
                            risk_decision,
                            run_id=self.run_id,
                            decision_id=decision_id,
                            timestamp=timestamp,
                        )
                        rejection_reasons.extend(risk_decision.rejection_reasons)
                    if (
                        risk_decision is not None
                        and risk_decision.approved
                        and risk_decision.approval is not None
                    ):
                        if not self.risk_gate.verify_approval(
                            risk_decision.approval,
                            now=now,
                        ):
                            raise RuntimeError("RiskGate returned an invalid approval")
                        order = self.oms.submit(risk_decision.approval, now=now)
                        self.order_times.append(now)
                        self.audit.record(
                            "A5",
                            "paper_order_state",
                            order,
                            run_id=self.run_id,
                            decision_id=decision_id,
                            timestamp=timestamp,
                        )
                        if order.filled_units > 0 and order.average_fill_price is not None:
                            spec = self.risk_gate.get_instrument_spec(symbol)
                            fill_price = quantize_price(
                                float(order.average_fill_price),
                                spec,
                                order.side,
                            )
                            managed = exit_supervisor.open_position(
                                side=order.side,
                                entry_price=fill_price,
                                units=order.filled_units,
                                stop_price=order.stop_loss,
                                target_price=order.take_profit,
                                instrument_spec=spec,
                            )
                            self.active_trades[symbol] = _LiveManagedTrade(
                                symbol=symbol,
                                decision_id=decision_id,
                                managed=managed,
                                entry_timestamp=timestamp,
                                decision_price=float(history["close"].iloc[-1]),
                                expected_fill_price=risk_decision.approval.entry_price,
                                average_fill_price=float(order.average_fill_price),
                                units=order.filled_units,
                            )
                            self.audit.record(
                                "A5",
                                "paper_fill",
                                {
                                    "units": order.filled_units,
                                    "average_fill_price": fill_price,
                                },
                                run_id=self.run_id,
                                decision_id=decision_id,
                                timestamp=timestamp,
                            )
        bar_payload = {
            "symbol": symbol,
            "timestamp": timestamp.isoformat(),
            "open": float(bar["open"]),
            "high": float(bar["high"]),
            "low": float(bar["low"]),
            "close": float(bar["close"]),
            "volume": float(bar["volume"]),
        }
        return {
            "strategy_status": (
                "live_paper_active" if lookback_ready else "warming_up"
            ),
            "data_source": type(self.feed).__name__,
            "symbol": symbol,
            "timestamp": timestamp.isoformat(),
            "market_bar": bar_payload,
            "pred_len": self.pred_len,
            "alpha_forecast": alpha_forecast,
            "regime_label": macro.regime_label,
            "permutation_entropy": macro.permutation_entropy,
            "regime_permission_multiplier": macro.regime_permission_multiplier,
            "decision_id": decision_id,
            "recent_signal_rejections": rejection_reasons,
            "open_positions": self._open_position_count(),
            "equity": self.equity,
            "daily_pnl": self.daily_pnl.get(fx_day(now), 0.0),
        }

    def _risk_context(
        self,
        *,
        bars: pd.DataFrame,
        now: datetime,
        timestamp: pd.Timestamp,
        blackout_active: bool,
    ) -> RiskContext:
        while self.order_times and (
            now - self.order_times[0]
        ).total_seconds() >= 60:
            self.order_times.popleft()
        returns = bars["close"].pct_change().dropna().to_numpy(dtype=float)
        open_risk = sum(
            trade.managed.remaining_units
            * trade.managed.risk_unit
            * self.contract_value
            * float(self.risk_gate.get_instrument_spec(trade.symbol).contract_multiplier)
            for trade in self.active_trades.values()
        )
        for order in self.oms.orders:
            if order.state not in ACTIVE_ORDER_STATES:
                continue
            remaining_units = (
                order.units
                if order.state is OrderState.UNKNOWN
                else max(0.0, order.units - order.filled_units)
            )
            open_risk += (
                abs(order.entry_price - order.stop_loss)
                * remaining_units
                * self.contract_value
                * float(
                    self.risk_gate.get_instrument_spec(order.symbol).contract_multiplier
                )
            )
        return RiskContext(
            equity=self.equity,
            daily_pnl=self.daily_pnl.get(fx_day(now), 0.0),
            peak_equity=self.peak_equity,
            open_positions=self._open_position_count(),
            orders_last_minute=len(self.order_times),
            reference_price=float(bars["close"].iloc[-1]),
            now=now,
            event_blackouts=(
                (EventBlackout(now, now),) if blackout_active else ()
            ),
            portfolio_returns=tuple(float(value) for value in returns),
            data_timestamp=timestamp.to_pydatetime(),
            heartbeat_timestamp=now,
            max_data_age_seconds=self.max_staleness_seconds
            + self.interval.total_seconds(),
            reconciliation_halted=self.oms.reconciliation_halted,
            fx_day=fx_day(now),
            open_position_risk=open_risk,
        )

    def _open_position_count(self) -> int:
        symbols = {
            position.symbol for position in self.oms.worst_case_positions
        }
        symbols.update(
            order.symbol
            for order in self.oms.orders
            if order.state in ACTIVE_ORDER_STATES
        )
        return len(symbols)

    def _record_live_close(
        self,
        *,
        active: _LiveManagedTrade,
        timestamp: pd.Timestamp,
        bar: pd.Series,
        bars: pd.DataFrame,
        exit_price: float,
        exit_reason: str,
        tca_tracker: TCATracker,
    ) -> None:
        side_multiplier = 1.0 if active.managed.side == "long" else -1.0
        contract_multiplier = float(
            self.risk_gate.get_instrument_spec(active.symbol).contract_multiplier
        )
        pnl = (
            (exit_price - active.average_fill_price)
            * side_multiplier
            * active.units
            * self.contract_value
            * contract_multiplier
            - 2 * self.commission * active.units
        )
        self.equity += pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        date_key = fx_day(_utc_datetime(timestamp))
        self.daily_pnl[date_key] = self.daily_pnl.get(date_key, 0.0) + pnl
        later_closes = bars.loc[bars.index > active.entry_timestamp, "close"]
        tca_record = tca_tracker.record(
            symbol=active.symbol,
            decision_id=active.decision_id,
            side=active.managed.side,
            decision_price=active.decision_price,
            arrival_price=active.expected_fill_price,
            target_qty=active.units,
            filled_qty=active.units,
            avg_fill_price=active.average_fill_price,
            explicit_fees=2 * self.commission * active.units,
            end_of_window_price=float(bar["close"]),
            contract_multiplier=(
                self.contract_value * contract_multiplier
            ),
            post_fill_closes=tuple(
                float(value) for value in later_closes.iloc[:6]
            ),
        )
        self.audit.record(
            "A6",
            "paper_trade_closed",
            {
                "symbol": active.symbol,
                "decision_id": active.decision_id,
                "exit_timestamp": timestamp.isoformat(),
                "exit_price_estimate": exit_price,
                "exit_reason": exit_reason,
                "pnl_estimate": pnl,
                "tca": asdict(tca_record),
            },
            run_id=self.run_id,
            decision_id=active.decision_id,
            timestamp=timestamp,
        )
        self.active_trades.pop(active.symbol, None)


def get_live_cycle_provider(
    *,
    oms: OrderManagementSystem,
    risk_gate: RiskGate,
    audit_service: AuditService,
    symbols: Iterable[str],
    forecaster: Any,
    feed: Any | None = None,
    market_feed: str = "oanda_practice",
    timeframe: str = "1m",
    lookback: int = 400,
    pred_len: int = 1,
    seed: int = 42,
    **options: Any,
) -> LiveCycleProvider:
    """Construct an injected or OANDA/Binance practice-feed strategy provider."""
    if feed is None:
        if market_feed == "oanda_practice":
            feed = OandaPracticeCandleFeed()
        elif market_feed == "binance_testnet":
            feed = BinanceTestnetKlineFeed()
        else:
            raise ValueError("market_feed must be oanda_practice or binance_testnet")
    return LiveCycleProvider(
        oms=oms,
        risk_gate=risk_gate,
        audit_service=audit_service,
        symbols=symbols,
        feed=feed,
        forecaster=forecaster,
        timeframe=timeframe,
        lookback=lookback,
        pred_len=pred_len,
        seed=seed,
        **options,
    )


@dataclass(frozen=True)
class ReplayConfig:
    lookback: int = 400
    pred_len: int = 120
    risk_window: int = 250
    timeframe: str = "1d"
    bar_timestamp_convention: str = "start"
    initial_equity: float = 100_000.0
    risk_pct: float = 0.0025
    contract_value: float = 1.0
    max_slippage: float = 0.0
    spread: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    max_spread: float = 1.0
    market_spread_normal: bool = True
    minimum_risk_reward: float = 1.5
    commission_per_unit: float = 0.0
    exit_slippage_per_unit: float = 0.0
    spread_multiplier: float = 1.0
    stop_tick_stress: int = 0
    volatility_target: float = 0.01
    volatility_min_multiplier: float = 0.5
    volatility_max_multiplier: float = 1.25
    taker_fee_bps: float = 0.0
    maker_fee_bps: float = 0.0
    funding_drag_bps_per_8h: float = 0.0
    periods_per_year: int = 252
    max_data_age_seconds: float = 86_400.0
    max_hold_bars: int | None = None
    structure_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lookback < 1 or self.pred_len < 1 or self.risk_window < 1:
            raise ValueError("lookback, pred_len, and risk_window must be positive")
        if self.timeframe.strip().lower() not in {"1m", "5m", "15m", "30m", "1h", "4h", "1d"}:
            raise ValueError("Unsupported replay timeframe")
        if self.bar_timestamp_convention not in {"start", "end"}:
            raise ValueError("bar_timestamp_convention must be 'start' or 'end'")
        for name in (
            "initial_equity",
            "risk_pct",
            "contract_value",
            "max_slippage",
            "spread",
            "commission",
            "slippage",
            "max_spread",
            "minimum_risk_reward",
            "commission_per_unit",
            "exit_slippage_per_unit",
            "max_data_age_seconds",
            "volatility_target",
            "volatility_min_multiplier",
            "volatility_max_multiplier",
            "taker_fee_bps",
            "maker_fee_bps",
            "funding_drag_bps_per_8h",
        ):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.initial_equity <= 0 or self.contract_value <= 0:
            raise ValueError("initial_equity and contract_value must be positive")
        if not 0 < self.risk_pct <= 1:
            raise ValueError("risk_pct must be in (0, 1]")
        if (
            self.volatility_target <= 0
            or self.volatility_min_multiplier <= 0
            or self.volatility_min_multiplier > self.volatility_max_multiplier
        ):
            raise ValueError("volatility target and multiplier bounds are invalid")
        if any(
            getattr(self, name) < 0
            for name in (
                "max_slippage",
                "spread",
                "commission",
                "slippage",
                "max_spread",
                "commission_per_unit",
                "exit_slippage_per_unit",
                "taker_fee_bps",
                "maker_fee_bps",
                "funding_drag_bps_per_8h",
            )
        ):
            raise ValueError("Costs and slippage limits cannot be negative")
        if self.minimum_risk_reward <= 0 or self.periods_per_year < 1:
            raise ValueError("minimum_risk_reward and periods_per_year must be positive")
        if not math.isfinite(self.spread_multiplier) or self.spread_multiplier < 1.0:
            raise ValueError("spread_multiplier must be finite and at least 1.0")
        if isinstance(self.stop_tick_stress, bool) or self.stop_tick_stress not in {0, 1, 2}:
            raise ValueError("stop_tick_stress must be 0, 1, or 2")
        if self.max_data_age_seconds <= 0:
            raise ValueError("max_data_age_seconds must be positive")
        if self.max_hold_bars is None:
            object.__setattr__(self, "max_hold_bars", self.pred_len)
        if (
            isinstance(self.max_hold_bars, bool)
            or not isinstance(self.max_hold_bars, int)
            or self.max_hold_bars < 1
        ):
            raise ValueError("max_hold_bars must be a positive integer")
        if not isinstance(self.market_spread_normal, bool):
            raise ValueError("market_spread_normal must be boolean")


MacroEventsProvider = Callable[
    [datetime, pd.DataFrame],
    Iterable[Mapping[str, Any]],
]
TriggerEvaluator = Callable[..., TriggerDecision]


class ReplayResult(dict[str, Any]):
    """Mapping-compatible report plus JSON-ready artifacts for inspection."""

    def __init__(
        self,
        *args: Any,
        artifacts: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.artifacts = dict(artifacts or {"bars": [], "decisions": []})


@dataclass
class _ActiveReplayPosition:
    managed: ManagedPosition
    decision_id: str
    entry_bar_index: int
    fill_price: float
    average_fill_price: float
    expected_fill_price: float
    target_units: float
    equity_before: float
    decision_trace: dict[str, Any]
    pnl: float = 0.0
    exit_orders: list[dict[str, Any]] = field(default_factory=list)


def _forecast_artifact(
    forecast: Mapping[str, Any],
    future_timestamps: pd.Index,
    *,
    fallback_price: float,
) -> dict[str, Any]:
    summary = forecast.get("summary")
    if not isinstance(summary, Mapping):
        return {"bands": [], "calibration_observation_count": None}
    calibration_count = summary.get("calibration_observation_count")
    horizons = summary.get("horizons")
    bands: list[dict[str, Any]] = []
    if isinstance(horizons, (list, tuple)):
        for index, horizon in enumerate(horizons):
            if not isinstance(horizon, Mapping):
                continue
            quantiles = horizon.get("cumulative_return_quantiles")
            conformal = horizon.get("calibrated_cumulative_return_interval")
            if not isinstance(quantiles, Mapping):
                continue
            if index >= len(future_timestamps):
                break
            price = float(forecast.get("entry_price", fallback_price))
            band: dict[str, Any] = {
                "horizon": index + 1,
                "timestamp": pd.Timestamp(future_timestamps[index]).isoformat(),
                "q10_price": price * (1 + float(quantiles["q10"])),
                "q50_price": price * (1 + float(quantiles["q50"])),
                "q90_price": price * (1 + float(quantiles["q90"])),
                "conformal_lower_price": None,
                "conformal_upper_price": None,
            }
            if (
                isinstance(conformal, Mapping)
                and isinstance(calibration_count, (int, float))
                and calibration_count > 0
            ):
                band["conformal_lower_price"] = price * (
                    1 + float(conformal["lower"])
                )
                band["conformal_upper_price"] = price * (
                    1 + float(conformal["upper"])
                )
            bands.append(band)
    if not bands:
        path_summary = summary.get("path_summary")
        samples = (
            path_summary.get("terminal_return_samples")
            if isinstance(path_summary, Mapping)
            else None
        )
        if (
            isinstance(samples, (list, tuple))
            and samples
            and len(future_timestamps)
        ):
            returns = np.asarray(samples, dtype=float)
            if not np.isfinite(returns).all():
                raise ValueError("Forecast terminal samples must be finite")
            entry_price = float(forecast.get("entry_price", fallback_price))
            q10, q50, q90 = np.quantile(returns, [0.1, 0.5, 0.9])
            bands.append(
                {
                    "horizon": len(future_timestamps),
                    "timestamp": pd.Timestamp(future_timestamps[-1]).isoformat(),
                    "q10_price": entry_price * float(np.exp(q10)),
                    "q50_price": entry_price * float(np.exp(q50)),
                    "q90_price": entry_price * float(np.exp(q90)),
                    "conformal_lower_price": None,
                    "conformal_upper_price": None,
                }
            )
    uncertainty = {}
    if isinstance(summary.get("path_summary"), Mapping):
        uncertainty = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in summary["path_summary"].items()
            if isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
        }
    artifact = {
        "bands": bands,
        "calibration_observation_count": (
            int(calibration_count)
            if isinstance(calibration_count, (int, float))
            else None
        ),
        "uncertainty": uncertainty,
        "barrier_probabilities": summary.get("barrier_probabilities"),
        "path_trade_metrics": summary.get("path_trade_metrics"),
        "monte_carlo_standard_error": summary.get(
            "monte_carlo_standard_error"
        ),
        "sampling": forecast.get("sampling"),
        "health": forecast.get("health"),
    }
    return artifact


def summarize_forecast_for_audit(
    forecast: Mapping[str, Any],
    future_timestamps: pd.Index,
    *,
    fallback_price: float,
) -> dict[str, Any]:
    """Keep scalar forecast metadata and quantile summaries, not sampled paths."""
    compact_summary = _forecast_artifact(
        forecast,
        future_timestamps,
        fallback_price=fallback_price,
    )
    raw_summary = forecast.get("summary")
    if isinstance(raw_summary, Mapping):
        for key in (
            "path_count",
            "confidence_score",
            "barrier_probabilities",
            "path_trade_metrics",
            "monte_carlo_standard_error",
        ):
            value = raw_summary.get(key)
            if isinstance(value, Mapping) and key in {
                "barrier_probabilities", "path_trade_metrics"
            }:
                compact_summary[key] = value
            elif (
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                and math.isfinite(float(value))
            ):
                compact_summary[key] = (
                    value.item() if isinstance(value, np.generic) else value
                )
    audit_forecast: dict[str, Any] = {
        "entry_price": float(forecast.get("entry_price", fallback_price)),
        "summary": compact_summary,
    }
    for key in (
        "model_fingerprint",
        "model_version",
        "model_sha256",
        "tokenizer_sha256",
        "n_paths",
        "pred_len",
        "sampling",
        "health",
        "stochastic_probe",
    ):
        value = forecast.get(key)
        if isinstance(value, Mapping) and key in {"sampling", "health"}:
            audit_forecast[key] = dict(value)
        elif isinstance(value, (str, int, float)) and (
            not isinstance(value, float) or math.isfinite(value)
        ):
            audit_forecast[key] = value
    return audit_forecast


def _risk_checks(
    risk_gate: RiskGate,
    context: RiskContext,
    proposal: Any,
    decision: Any,
    symbol: str,
) -> list[dict[str, Any]]:
    limits = risk_gate.limits
    reasons = set(decision.rejection_reasons)
    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        measured: Any,
        limit: Any,
        passed: bool | None,
        reason: str | None = None,
    ) -> None:
        checks.append(
            {
                "name": name,
                "status": (
                    "NOT_EVALUATED"
                    if passed is None
                    else "PASS"
                    if passed
                    else "FAIL"
                ),
                "measured": measured,
                "limit": limit,
                "reason": reason,
            }
        )

    instrument = risk_gate.get_instrument_spec(symbol)
    instrument_ok = instrument is not None and instrument.settlement_mode == "T+0"
    add(
        "approved_intraday_instrument",
        (
            {
                "symbol": symbol,
                "settlement_mode": instrument.settlement_mode,
            }
            if instrument is not None
            else {"symbol": symbol, "settlement_mode": None}
        ),
        "registered T+0 instrument",
        instrument_ok,
        next(
            (
                reason
                for reason in reasons
                if reason
                in {
                    "instrument_not_approved",
                    "instrument_not_intraday_eligible",
                }
            ),
            None,
        ),
    )
    try:
        now = pd.Timestamp(context.now)
        data_ts = pd.Timestamp(context.data_timestamp) if context.data_timestamp else None
        heartbeat_ts = (
            pd.Timestamp(context.heartbeat_timestamp)
            if context.heartbeat_timestamp
            else None
        )
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        if data_ts is not None and data_ts.tzinfo is None:
            data_ts = data_ts.tz_localize("UTC")
        if heartbeat_ts is not None and heartbeat_ts.tzinfo is None:
            heartbeat_ts = heartbeat_ts.tz_localize("UTC")
        freshness = [
            (now - timestamp).total_seconds()
            for timestamp in (data_ts, heartbeat_ts)
            if timestamp is not None
        ]
        freshness_ok = (
            data_ts is not None
            and heartbeat_ts is not None
            and all(0 <= age <= context.max_data_age_seconds for age in freshness)
        )
    except (TypeError, ValueError, OverflowError):
        freshness = []
        freshness_ok = False
    freshness_reasons = {
        "evaluation_timestamp_invalid",
        "data_timestamp_missing",
        "heartbeat_timestamp_missing",
        "data_timestamp_invalid",
        "heartbeat_timestamp_invalid",
        "data_timestamp_in_future",
        "heartbeat_timestamp_in_future",
        "stale_market_data",
        "stale_heartbeat",
    }
    freshness_reason = next(
        (reason for reason in reasons if reason in freshness_reasons),
        None,
    )
    add(
        "market_and_heartbeat_freshness",
        freshness,
        {"max_age_seconds": context.max_data_age_seconds},
        False if freshness_reason else (
            freshness_ok if instrument_ok else None
        ),
        freshness_reason,
    )
    early_gate_rejection = (
        not instrument_ok
        or not freshness_ok
        or context.reconciliation_halted
        or "price_not_on_tick" in reasons
    )
    add(
        "reconciliation",
        context.reconciliation_halted,
        False,
        False if "reconciliation_halted" in reasons else (
            None if not instrument_ok or not freshness_ok else not context.reconciliation_halted
        ),
        "reconciliation_halted" if "reconciliation_halted" in reasons else None,
    )
    prices = (
        *getattr(proposal, "entry_zone", ()),
        getattr(proposal, "invalidation_level", None),
        getattr(proposal, "target_level", None),
    )
    tick_aligned = bool(instrument) and all(
        price is not None and price_is_tick_aligned(price, instrument)
        for price in prices
    )
    add(
        "proposal_tick_alignment",
        list(prices),
        str(instrument.tick_size) if instrument is not None else None,
        False if "price_not_on_tick" in reasons else (
            None if not instrument_ok or not freshness_ok or context.reconciliation_halted else tick_aligned
        ),
        "price_not_on_tick" if "price_not_on_tick" in reasons else None,
    )
    detailed_checks_ready = not early_gate_rejection and tick_aligned
    add(
        "daily_loss",
        context.daily_pnl,
        f"> {-context.equity * limits.daily_loss_limit_pct}",
        None if not detailed_checks_ready else context.daily_pnl > -context.equity * limits.daily_loss_limit_pct,
        "daily_loss_limit_exceeded" if "daily_loss_limit_exceeded" in reasons else None,
    )
    drawdown = max(
        0.0,
        (context.peak_equity - context.equity) / context.peak_equity,
    )
    add(
        "maximum_drawdown",
        drawdown,
        f"< {limits.max_drawdown_pct}",
        None if not detailed_checks_ready else drawdown < limits.max_drawdown_pct,
        "maximum_drawdown_exceeded" if "maximum_drawdown_exceeded" in reasons else None,
    )
    add(
        "open_positions",
        context.open_positions,
        f"< {limits.max_open_positions}",
        None if not detailed_checks_ready else context.open_positions < limits.max_open_positions,
        "maximum_open_positions_reached" if "maximum_open_positions_reached" in reasons else None,
    )
    add(
        "orders_per_minute",
        context.orders_last_minute,
        f"< {limits.max_orders_per_minute}",
        None if not detailed_checks_ready else context.orders_last_minute < limits.max_orders_per_minute,
        "maximum_orders_per_minute_reached" if "maximum_orders_per_minute_reached" in reasons else None,
    )
    try:
        blackout_active = any(
            window.contains(_utc_datetime(context.now))
            for window in context.event_blackouts
        )
    except (TypeError, ValueError, OverflowError):
        blackout_active = None
    add(
        "event_blackout",
        blackout_active,
        False,
        None if not detailed_checks_ready or blackout_active is None else not blackout_active,
        "event_blackout_active" if "event_blackout_active" in reasons else None,
    )
    collar = context.reference_price * limits.price_collar_pct
    entry_zone = getattr(proposal, "entry_zone", None)
    collar_pass = (
        entry_zone is not None
        and entry_zone[0] >= context.reference_price - collar
        and entry_zone[1] <= context.reference_price + collar
    )
    add(
        "price_collar",
        list(entry_zone) if entry_zone is not None else None,
        {
            "min": context.reference_price - collar,
            "max": context.reference_price + collar,
        },
        None if not detailed_checks_ready else (
            False if "price_collar_breached" in reasons else collar_pass
        ),
        "price_collar_breached" if "price_collar_breached" in reasons else None,
    )
    add(
        "portfolio_var",
        decision.portfolio_var,
        context.equity * limits.max_var_pct_equity,
        None if not detailed_checks_ready or decision.portfolio_var is None else (
            decision.portfolio_var <= context.equity * limits.max_var_pct_equity
        ),
        "portfolio_var_limit_exceeded" if "portfolio_var_limit_exceeded" in reasons else None,
    )
    add(
        "portfolio_expected_shortfall",
        decision.portfolio_es,
        context.equity * limits.max_es_pct_equity,
        None if not detailed_checks_ready or decision.portfolio_es is None else (
            decision.portfolio_es <= context.equity * limits.max_es_pct_equity
        ),
        "portfolio_es_limit_exceeded" if "portfolio_es_limit_exceeded" in reasons else None,
    )
    return checks


class ReplayRunner:
    """Run injected A1-A5 services over historical bars and audit every stage.

    Replay deliberately requires ``MockBroker``: it must never send historical
    signals to a live broker. Forecaster, macro extractor, and data are supplied
    by the application; deterministic A3/A4 decisions use the production code.
    """

    def __init__(
        self,
        *,
        forecaster: Any,
        macro_agent: MacroAgent,
        risk_gate: RiskGate,
        oms: OrderManagementSystem,
        audit_service: AuditService,
        config: ReplayConfig | None = None,
        macro_events_provider: MacroEventsProvider | None = None,
        trigger_evaluator: TriggerEvaluator = evaluate_trade_setup,
        stop_requested: Callable[[], bool] | None = None,
        telemetry_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        if not callable(getattr(forecaster, "forecast", None)):
            raise TypeError("forecaster must provide a forecast method")
        if not isinstance(macro_agent, MacroAgent):
            raise TypeError("macro_agent must be a MacroAgent")
        if not isinstance(risk_gate, RiskGate):
            raise TypeError("risk_gate must be a RiskGate")
        if not isinstance(oms, OrderManagementSystem) or oms.risk_gate is not risk_gate:
            raise TypeError("oms must use the supplied risk_gate")
        if not isinstance(oms.broker, MockBroker):
            raise TypeError("Historical replay requires MockBroker; live brokers are forbidden")
        if not isinstance(audit_service, AuditService):
            raise TypeError("audit_service must be an AuditService")
        if macro_events_provider is not None and not callable(macro_events_provider):
            raise TypeError("macro_events_provider must be callable")
        if not callable(trigger_evaluator):
            raise TypeError("trigger_evaluator must be callable")
        if stop_requested is not None and not callable(stop_requested):
            raise TypeError("stop_requested must be callable")
        if telemetry_callback is not None and not callable(telemetry_callback):
            raise TypeError("telemetry_callback must be callable")
        self.forecaster = forecaster
        self.macro_agent = macro_agent
        self.risk_gate = risk_gate
        self.oms = oms
        self.audit = audit_service
        self.config = config or ReplayConfig()
        self.macro_events_provider = macro_events_provider
        self.trigger_evaluator = trigger_evaluator
        self.stop_requested = stop_requested
        self.telemetry_callback = telemetry_callback

    def run(
        self,
        source: str | Path | pd.DataFrame,
        *,
        symbol: str | None = None,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        stride: int = 1,
        seed: int = 42,
        run_id: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> ReplayResult:
        """Replay a CSV or frame, evaluating every ``stride``-th window."""
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        if run_id is not None and (
            not isinstance(run_id, str) or not run_id.strip()
        ):
            raise ValueError("run_id must be a non-empty string when supplied")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")
        seed_generators(seed)
        source_path = Path(source) if isinstance(source, (str, Path)) else None
        if source_path is not None and source_path.is_dir():
            files = sorted(source_path.glob("*.csv"))
            if not files:
                raise ValueError(f"No CSV replay files found in {source_path}")
            reports = [
                self._run_frame(
                    load_market_data(path),
                    symbol=symbol or path.stem,
                    start=start,
                    end=end,
                    stride=stride,
                    seed=seed,
                    run_id=(
                        f"{run_id}-{path.stem}"
                        if run_id is not None
                        else None
                    ),
                    progress_callback=progress_callback,
                )
                for path in files
            ]
            return self._combine_reports(reports)
        return self._run_frame(
            load_market_data(source),
            symbol=symbol or (source_path.stem if source_path else "REPLAY"),
            start=start,
            end=end,
            stride=stride,
            seed=seed,
            run_id=run_id,
            progress_callback=progress_callback,
        )

    def _run_frame(
        self,
        frame: pd.DataFrame,
        *,
        symbol: str,
        start: datetime | str | None,
        end: datetime | str | None,
        stride: int,
        seed: int,
        run_id: str | None,
        progress_callback: Callable[[int, int], None] | None,
    ) -> ReplayResult:
        if start is not None:
            frame = frame.loc[frame.index >= _utc_timestamp(start)]
        if end is not None:
            frame = frame.loc[frame.index <= _utc_timestamp(end)]
        if len(frame) < self.config.lookback + self.config.pred_len:
            raise ValueError(
                "Replay requires at least lookback + pred_len rows after date filtering"
            )
        instrument_spec = self.risk_gate.get_instrument_spec(symbol)
        if instrument_spec is None:
            raise ValueError(
                f"Replay symbol {symbol!r} is not in the approved instrument registry"
            )
        if instrument_spec.settlement_mode != "T+0":
            raise ValueError(
                f"Replay symbol {symbol!r} is not eligible for intraday execution"
            )
        self.macro_agent.reset_regime()

        seed_generators(seed)
        set_forecaster_seed = getattr(self.forecaster, "set_seed", None)
        if callable(set_forecaster_seed):
            set_forecaster_seed(seed)
        run_id = run_id or uuid.uuid4().hex
        config_dict = asdict(self.config)
        self.audit.record(
            "A6",
            "replay_started",
            {
                "symbol": symbol,
                "rows": len(frame),
                "stride": stride,
                "config": config_dict,
                "forecaster": type(self.forecaster).__name__,
                "seed": seed,
                "model_identifier": getattr(
                    self.forecaster, "model_identifier", None
                ),
                "tokenizer_identifier": getattr(
                    self.forecaster, "tokenizer_identifier", None
                ),
                "model_fingerprint": getattr(
                    self.forecaster, "model_fingerprint", None
                ),
                "limits_digest": self.risk_gate.limits_digest,
            },
            run_id=run_id,
            timestamp=frame.index[0],
        )
        equity = self.config.initial_equity
        peak_equity = equity
        bar_timestamps = frame.index
        open_values = frame["open"].to_numpy(dtype=float)
        high_values = frame["high"].to_numpy(dtype=float)
        low_values = frame["low"].to_numpy(dtype=float)
        close_values = frame["close"].to_numpy(dtype=float)
        volume_values = frame["volume"].to_numpy(dtype=float)
        close_returns = frame["close"].pct_change().to_numpy(dtype=float)
        daily_pnl_by_date: dict[Any, float] = {}
        closed_returns: list[float] = []
        order_times: deque[datetime] = deque()
        trade_results: list[dict[str, Any]] = []
        tca_tracker = TCATracker()
        slippages: list[float] = []
        approved_count = 0
        regime_cursor = 0
        bar_artifacts = []
        for index, timestamp in enumerate(bar_timestamps):
            bar_artifacts.append({
                "index": index,
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "open": float(open_values[index]),
                "high": float(high_values[index]),
                "low": float(low_values[index]),
                "close": float(close_values[index]),
                "volume": float(volume_values[index]),
                "regime_label": None,
                "permutation_entropy": None,
                "efficiency_ratio": None,
                "blackout_active": None,
                "stop_loss": None,
                "take_profit": None,
                "markers": [],
            })
        decision_artifacts: list[dict[str, Any]] = []
        exit_supervisor = ExitSupervisor(
            max_hold_bars=min(
                self.config.max_hold_bars or self.config.pred_len,
                self.config.pred_len,
            ),
            max_slippage=self.config.exit_slippage_per_unit,
        )
        fill_model = FillModel(
            spread_multiplier=self.config.spread_multiplier,
            stop_tick_stress=self.config.stop_tick_stress,
            slippage_ticks=0.0,
        )
        self.oms.reconcile_once()

        final_cursor = len(frame) - self.config.pred_len + 1
        cursors = range(self.config.lookback, final_cursor, stride)
        processed_windows = 0
        halted_by_kill_switch = False
        active_positions: list[_ActiveReplayPosition] = []
        pending_forecasts: list[tuple[int, dict[str, Any]]] = []
        last_processed_bar = -1

        def record_matured_forecasts(before_index: int, *, flush: bool = False) -> None:
            record_outcome = getattr(self.forecaster, "record_outcome", None)
            if not callable(record_outcome):
                pending_forecasts.clear()
                return
            remaining: list[tuple[int, dict[str, Any]]] = []
            for expiry_index, forecast_result in pending_forecasts:
                if expiry_index > last_processed_bar:
                    if not flush:
                        remaining.append((expiry_index, forecast_result))
                    continue
                if not flush and expiry_index >= before_index:
                    remaining.append((expiry_index, forecast_result))
                    continue
                start_index = int(forecast_result["_outcome_start_index"])
                actual = close_values[start_index : expiry_index + 1]
                record_outcome(forecast_result, actual)
            pending_forecasts[:] = remaining

        def publish_telemetry(
            *,
            now: datetime,
            portfolio_var: float | None = None,
            portfolio_es: float | None = None,
            blackout_active: bool | None = None,
        ) -> None:
            if self.telemetry_callback is None:
                return
            drawdown = max(0.0, (peak_equity - equity) / peak_equity)
            drawdown_tier = "NORMAL"
            for threshold, _ in self.risk_gate.limits.drawdown_tiers:
                if drawdown >= threshold:
                    drawdown_tier = f"{threshold:.0%}"
            self.telemetry_callback({
                "timestamp": now.isoformat(),
                "equity": equity,
                "daily_pnl": daily_pnl_by_date.get(fx_day(now), 0.0),
                "peak_equity": peak_equity,
                "drawdown_pct": drawdown,
                "drawdown_tier": drawdown_tier,
                "portfolio_var": portfolio_var,
                "portfolio_es": portfolio_es,
                "exposure_units": self.oms.worst_case_exposure_units,
                "orders_last_minute": sum(
                    0 <= (now - timestamp).total_seconds() < 60
                    for timestamp in order_times
                ),
                "blackout_active": blackout_active,
            })

        def record_exit_actions(
            active: _ActiveReplayPosition,
            bar_index: int,
            actions: Iterable[ExitOrder],
        ) -> None:
            nonlocal equity, peak_equity
            timestamp = pd.Timestamp(frame.index[bar_index])
            bar = frame.iloc[bar_index]
            side_multiplier = (
                1.0 if active.managed.side == "long" else -1.0
            )
            contract_multiplier = float(instrument_spec.contract_multiplier)
            for action in actions:
                realized_exit_price = fill_model.exit_price(
                    action.limit_price,
                    action.side,
                    bar=bar,
                    tick_size=float(instrument_spec.tick_size),
                    reason=action.reason,
                    spread=self.config.spread,
                    slippage=self.config.exit_slippage_per_unit,
                )
                if realized_exit_price is None:
                    continue
                self.oms.apply_replay_exit_fill(
                    symbol=symbol,
                    side=active.managed.side,
                    units=action.units,
                )
                self.oms.reconcile_once()
                realized_pnl = (
                    (realized_exit_price - active.fill_price)
                    * side_multiplier
                    * action.units
                    * self.config.contract_value
                    * contract_multiplier
                    - 2 * self.config.commission_per_unit * action.units
                )
                active.pnl += realized_pnl
                equity += realized_pnl
                peak_equity = max(peak_equity, equity)
                date_key = fx_day(_utc_datetime(timestamp))
                daily_pnl_by_date[date_key] = (
                    daily_pnl_by_date.get(date_key, 0.0) + realized_pnl
                )
                exit_record = {
                    **asdict(action),
                    "simulated_fill_price": realized_exit_price,
                }
                active.exit_orders.append(exit_record)
                bar_artifacts[bar_index]["markers"].append(
                    {
                        "kind": (
                            "exit" if action.is_final else "partial_exit"
                        ),
                        "decision_id": active.decision_id,
                        "side": action.side,
                        "price": realized_exit_price,
                        "reason": action.reason,
                    }
                )
                self.audit.record(
                    "A6",
                    "exit_order_generated",
                    exit_record,
                    run_id=run_id,
                    decision_id=active.decision_id,
                    timestamp=timestamp,
                )
                active.decision_trace["exit"] = {
                    "state": "closed" if action.is_final else "open",
                    "reason": action.reason if action.is_final else None,
                    "price": realized_exit_price if action.is_final else None,
                    "timestamp": timestamp.isoformat(),
                    "pnl": active.pnl,
                    "orders": list(active.exit_orders),
                }
                if not action.is_final:
                    continue

                entry_history_close = float(
                    frame["close"].iloc[active.entry_bar_index - 1]
                )
                post_fill_end = min(bar_index + 1, active.entry_bar_index + 7)
                post_fill_closes = tuple(
                    float(value)
                    for value in frame["close"].iloc[
                        active.entry_bar_index + 1 : post_fill_end
                    ]
                )
                fees = (
                    2
                    * self.config.commission_per_unit
                    * active.managed.initial_units
                )
                tca_record = tca_tracker.record(
                    symbol=symbol,
                    decision_id=active.decision_id,
                    side=active.managed.side,
                    decision_price=entry_history_close,
                    arrival_price=active.expected_fill_price,
                    target_qty=active.target_units,
                    filled_qty=active.managed.initial_units,
                    avg_fill_price=active.average_fill_price,
                    explicit_fees=fees,
                    end_of_window_price=float(bar["close"]),
                    contract_multiplier=(
                        self.config.contract_value * contract_multiplier
                    ),
                    post_fill_closes=post_fill_closes,
                )
                self.audit.record(
                    "A6",
                    "tca_recorded",
                    asdict(tca_record),
                    run_id=run_id,
                    decision_id=active.decision_id,
                    timestamp=timestamp,
                )
                return_fraction = active.pnl / active.equity_before
                trade = {
                    "decision_id": active.decision_id,
                    "symbol": symbol,
                    "side": active.managed.side,
                    "units": active.managed.initial_units,
                    "target_units": active.target_units,
                    "expected_fill_price": active.expected_fill_price,
                    "actual_fill_price": active.fill_price,
                    "exit_price": realized_exit_price,
                    "exit_timestamp": timestamp,
                    "pnl": active.pnl,
                    "return": return_fraction,
                    "equity_before": active.equity_before,
                    "equity_after": equity,
                    "exit_reason": action.reason,
                    "exit_reasons": [
                        order["reason"] for order in active.exit_orders
                    ],
                    "exit_orders": list(active.exit_orders),
                    "tca": asdict(tca_record),
                }
                trade_results.append(trade)
                closed_returns.append(return_fraction)
                active.decision_trace["outcome"] = "executed"
                active.decision_trace["exit"] = {
                    "state": "closed",
                    "reason": action.reason,
                    "price": realized_exit_price,
                    "timestamp": timestamp.isoformat(),
                    "pnl": active.pnl,
                    "orders": list(active.exit_orders),
                }
                self.audit.record(
                    "A6",
                    "trade_outcome",
                    trade,
                    run_id=run_id,
                    decision_id=active.decision_id,
                    timestamp=timestamp,
                )
                self.audit.record(
                    "A5",
                    "position_closed",
                    {"symbol": symbol, "decision_id": active.decision_id},
                    run_id=run_id,
                    decision_id=active.decision_id,
                    timestamp=timestamp,
                )
                active_positions.remove(active)

        def advance_positions_through(target_bar: int) -> None:
            nonlocal last_processed_bar
            for bar_index in range(last_processed_bar + 1, target_bar + 1):
                recent_bars = frame.iloc[max(0, bar_index - 19) : bar_index + 1]
                for active in list(active_positions):
                    actions = exit_supervisor.on_bar(
                        active.managed,
                        frame.iloc[bar_index],
                        recent_bars=recent_bars,
                        fee_per_side_per_unit=self.config.commission_per_unit,
                    )
                    record_exit_actions(active, bar_index, actions)
                last_processed_bar = bar_index

        for completed, cursor in enumerate(cursors, start=1):
            advance_positions_through(cursor - 1)
            record_matured_forecasts(cursor)
            if self.stop_requested is not None and self.stop_requested():
                for active in list(active_positions):
                    action = exit_supervisor.force_close(
                        active.managed,
                        float(frame["close"].iloc[cursor - 1]),
                    )
                    record_exit_actions(active, cursor - 1, (action,))
                self.oms.global_kill_switch(reason="operator_kill_switch")
                halted_by_kill_switch = True
                self.audit.record(
                    "A6",
                    "replay_halted_by_operator_kill_switch",
                    {"reason": "operator_kill_switch"},
                    run_id=run_id,
                    timestamp=frame.index[min(cursor, len(frame) - 1)],
                )
                break
            if progress_callback is not None:
                progress_callback(processed_windows, len(cursors))
            self.oms.reconcile_once()
            history = frame.iloc[cursor - self.config.lookback : cursor]
            future_timestamps = frame.index[
                cursor : cursor + self.config.pred_len
            ]
            now = _utc_datetime(frame.index[cursor])
            processed_windows += 1
            publish_telemetry(now=now)
            decision_id = f"{run_id}:{symbol}:{cursor}"
            decision_seed = int.from_bytes(
                hashlib.sha256(
                    f"{seed}:{symbol}:{pd.Timestamp(now).isoformat()}".encode("utf-8")
                ).digest()[:4],
                "big",
            )
            seed_generators(decision_seed)
            set_forecaster_seed = getattr(self.forecaster, "set_seed", None)
            if callable(set_forecaster_seed):
                set_forecaster_seed(decision_seed)
            decision_trace: dict[str, Any] = {
                "decision_id": decision_id,
                "symbol": symbol,
                "timestamp": now.isoformat(),
                "bar_index": cursor,
                "outcome": "evaluating",
                "rejection_stage": None,
                "rejection_reasons": [],
                "forecaster": {},
                "forecast_seed": decision_seed,
                "macro": {},
                "trigger": {},
                "risk_gate": {"evaluated": False, "checks": []},
                "approval": {
                    "present": False,
                    "signature_verified": None,
                },
                "execution": {"state": "not_submitted", "fill": None},
                "exit": {"state": "not_evaluated", "orders": []},
            }
            x_ts = pd.Series(history.index, index=history.index, name="timestamps")
            y_ts = pd.Series(
                future_timestamps,
                index=future_timestamps,
                name="timestamps",
            )

            forecast, latency = self._timed(
                lambda: self.forecaster.forecast(
                    bars_df=history.copy(),
                    x_ts=x_ts,
                    y_ts=y_ts,
                    pred_len=self.config.pred_len,
                )
            )
            if isinstance(forecast, dict):
                outcome_forecast = dict(forecast)
                outcome_forecast["_outcome_start_index"] = cursor
                pending_forecasts.append(
                    (cursor + self.config.pred_len - 1, outcome_forecast)
                )
            decision_trace["forecaster"] = _forecast_artifact(
                forecast,
                future_timestamps,
                fallback_price=float(history["close"].iloc[-1]),
            )
            self.audit.record(
                "A1",
                "forecast",
                summarize_forecast_for_audit(
                    forecast,
                    future_timestamps,
                    fallback_price=float(history["close"].iloc[-1]),
                ),
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )

            regime_snapshot = self.macro_agent.current_regime_snapshot
            for regime_index in range(regime_cursor, cursor):
                regime_snapshot = self.macro_agent.update_regime(
                    float(frame["close"].iloc[regime_index])
                )
                bar_artifacts[regime_index]["regime_label"] = (
                    regime_snapshot.regime_label
                )
                bar_artifacts[regime_index]["permutation_entropy"] = (
                    regime_snapshot.permutation_entropy
                )
            regime_cursor = cursor
            current_bar = bar_artifacts[cursor]
            current_bar["regime_label"] = regime_snapshot.regime_label
            current_bar["permutation_entropy"] = regime_snapshot.permutation_entropy
            events = (
                self.macro_events_provider(now, history.copy())
                if self.macro_events_provider is not None
                else ()
            )
            macro_assessments, latency = self._timed(
                lambda: self.macro_agent.ingest(events, now=now)
            )
            macro = (
                macro_assessments[-1]
                if macro_assessments
                else MacroAssessment(
                    event_type="None",
                    expected_impact=0.0,
                    confidence=1.0,
                    blackout_active=self.macro_agent.is_blackout_active(now),
                    scheduled_at=None,
                    blackout_start=None,
                    blackout_end=None,
                )
            )
            macro = replace(
                macro,
                permutation_entropy=regime_snapshot.permutation_entropy,
                regime_label=regime_snapshot.regime_label,
                regime_permission_multiplier=(
                    regime_snapshot.regime_permission_multiplier
                ),
            )
            decision_trace["macro"] = {
                **macro.to_dict(),
                "candidate_regime_label": regime_snapshot.candidate_regime_label,
            }
            current_bar["blackout_active"] = macro.blackout_active
            publish_telemetry(now=now, blackout_active=macro.blackout_active)
            self.audit.record(
                "A2",
                "macro_assessment",
                {
                    "assessments": macro_assessments,
                    "effective_assessment": macro,
                },
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )

            trigger_options: dict[str, Any] = {
                "spread": self.config.spread,
                "commission": self.config.commission,
                "slippage": self.config.slippage,
                "market_spread_normal": self.config.market_spread_normal,
                "max_spread": self.config.max_spread,
                "minimum_risk_reward": self.config.minimum_risk_reward,
                "structure_options": dict(self.config.structure_options),
            }
            if self.trigger_evaluator is evaluate_trade_setup:
                trigger_options["instrument_spec"] = instrument_spec
                trigger_options["pred_len"] = self.config.pred_len
                trigger_options["volatility_target"] = self.config.volatility_target
                trigger_options["volatility_min_multiplier"] = (
                    self.config.volatility_min_multiplier
                )
                trigger_options["volatility_max_multiplier"] = (
                    self.config.volatility_max_multiplier
                )
                trigger_options["taker_fee_bps"] = self.config.taker_fee_bps
                trigger_options["maker_fee_bps"] = self.config.maker_fee_bps
                trigger_options["funding_drag_bps_per_8h"] = (
                    self.config.funding_drag_bps_per_8h
                )
                trigger_options["timeframe"] = self.config.timeframe
            trigger_decision, latency = self._timed(
                lambda: self.trigger_evaluator(
                    forecast,
                    macro,
                    history,
                    **trigger_options,
                )
            )
            if trigger_decision.approved and trigger_decision.proposal is not None:
                if instrument_spec is not None:
                    try:
                        quantized_proposal = quantize_trade_proposal(
                            trigger_decision.proposal,
                            instrument_spec,
                            minimum_risk_reward=self.config.minimum_risk_reward,
                        )
                    except ValueError as error:
                        trigger_decision = replace(
                            trigger_decision,
                            approved=False,
                            proposal=None,
                            rejection_reasons=(str(error),),
                        )
                    else:
                        trigger_decision = replace(
                            trigger_decision,
                            proposal=quantized_proposal,
                        )
            decision_trace["trigger"] = {
                "approved": trigger_decision.approved,
                "setup_identified": trigger_decision.proposal is not None,
                "setup": (
                    trigger_decision.proposal.to_dict()
                    if trigger_decision.proposal is not None
                    else None
                ),
                "rejection_reasons": list(trigger_decision.rejection_reasons),
                "kronos_edge": trigger_decision.kronos_edge,
                "round_trip_cost": trigger_decision.round_trip_cost,
                "net_alpha": trigger_decision.net_alpha,
                "net_edge_threshold": trigger_decision.net_edge_threshold,
                "macro_adjusted_confidence": trigger_decision.macro_adjusted_confidence,
                "sigma_alpha": trigger_decision.sigma_alpha,
                "normalized_entropy": trigger_decision.normalized_entropy,
                "permutation_entropy": trigger_decision.permutation_entropy,
                "efficiency_ratio": trigger_decision.efficiency_ratio,
                "regime_label": trigger_decision.regime_label,
                "p_T": trigger_decision.p_T,
                "p_S": trigger_decision.p_S,
                "p_H": trigger_decision.p_H,
                "ev_net_fraction": trigger_decision.ev_net_fraction,
                "ev_unit": trigger_decision.ev_unit,
                "se_mc": trigger_decision.se_mc,
                "p_T_wilson_lower_95": trigger_decision.p_T_wilson_lower_95,
                "volatility_multiplier": trigger_decision.volatility_multiplier,
                "calibration_state": trigger_decision.calibration_state,
                "calibration_multiplier": trigger_decision.calibration_multiplier,
                "effective_sizing_multiplier": (
                    trigger_decision.volatility_multiplier
                    * trigger_decision.regime_multiplier
                    * trigger_decision.calibration_multiplier
                ),
            }
            current_bar["efficiency_ratio"] = trigger_decision.efficiency_ratio
            self.audit.record(
                "A3",
                "trigger_decision",
                trigger_decision,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )

            if not trigger_decision.approved or trigger_decision.proposal is None:
                decision_trace["outcome"] = "rejected"
                decision_trace["rejection_stage"] = "trigger"
                decision_trace["rejection_reasons"] = list(
                    trigger_decision.rejection_reasons
                )
                decision_trace["risk_gate"]["not_evaluated_reason"] = (
                    "trigger_veto"
                )
                self.audit.record(
                    "A4",
                    "risk_not_evaluated",
                    {
                        "reason": "A3 trigger did not approve a proposal",
                        "a3_rejection_reasons": trigger_decision.rejection_reasons,
                    },
                    run_id=run_id,
                    decision_id=decision_id,
                    timestamp=now,
                )
                self.audit.record(
                    "A5",
                    "order_not_submitted",
                    {"reason": "A3 trigger did not approve a proposal"},
                    run_id=run_id,
                    decision_id=decision_id,
                    timestamp=now,
                )
                decision_artifacts.append(decision_trace)
                continue

            while order_times and (now - order_times[0]).total_seconds() >= 60:
                order_times.popleft()
            historical_returns = close_returns[
                cursor - self.config.risk_window + 1 : cursor
            ]
            historical_returns = historical_returns[
                np.isfinite(historical_returns)
            ]
            event_blackouts = (
                (EventBlackout(now, now),) if macro.blackout_active else ()
            )
            mtm_equity = equity
            open_risk_to_stop = 0.0
            current_mark = float(frame["close"].iloc[cursor - 1])
            for active in active_positions:
                side_multiplier = 1.0 if active.managed.side == "long" else -1.0
                unrealized = (
                    (current_mark - active.fill_price)
                    * side_multiplier
                    * active.managed.remaining_units
                    * self.config.contract_value
                    * float(instrument_spec.contract_multiplier)
                )
                mtm_equity += unrealized
                open_risk_to_stop += (
                    active.managed.remaining_units
                    * active.managed.risk_unit
                    * self.config.contract_value
                    * float(instrument_spec.contract_multiplier)
                )
            risk_context = RiskContext(
                equity=equity,
                daily_pnl=daily_pnl_by_date.get(fx_day(now), 0.0),
                peak_equity=peak_equity,
                open_positions=len(active_positions),
                orders_last_minute=len(order_times),
                reference_price=float(history["close"].iloc[-1]),
                now=now,
                event_blackouts=event_blackouts,
                portfolio_returns=tuple(float(item) for item in historical_returns),
                data_timestamp=history.index[-1].to_pydatetime(),
                heartbeat_timestamp=now,
                max_data_age_seconds=self.config.max_data_age_seconds,
                reconciliation_halted=self.oms.reconciliation_halted,
                open_position_risk=open_risk_to_stop,
                mtm_equity=mtm_equity,
                open_risk_to_stop=open_risk_to_stop,
                fx_day=fx_day(now),
            )
            risk_decision, latency = self._timed(
                lambda: self.risk_gate.evaluate(
                    trigger_decision.proposal,
                    risk_context,
                    decision_id=decision_id,
                    symbol=symbol,
                    risk_pct=(
                        self.config.risk_pct
                        * trigger_decision.volatility_multiplier
                        * trigger_decision.regime_multiplier
                        * trigger_decision.calibration_multiplier
                    ),
                    contract_value=self.config.contract_value,
                    max_slippage=self.config.max_slippage,
                )
            )
            decision_trace["risk_gate"] = {
                "evaluated": True,
                "approved": risk_decision.approved,
                "rejection_reasons": list(risk_decision.rejection_reasons),
                "risk_amount": risk_decision.risk_amount,
                "units": risk_decision.units,
                "portfolio_var": risk_decision.portfolio_var,
                "portfolio_es": risk_decision.portfolio_es,
                "mode": risk_decision.mode.value,
                "checks": _risk_checks(
                    self.risk_gate,
                    risk_context,
                    trigger_decision.proposal,
                    risk_decision,
                    symbol,
                ),
            }
            self.audit.record(
                "A4",
                "risk_approval" if risk_decision.approved else "risk_veto",
                risk_decision,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )
            publish_telemetry(
                now=now,
                portfolio_var=risk_decision.portfolio_var,
                portfolio_es=risk_decision.portfolio_es,
                blackout_active=macro.blackout_active,
            )
            if not risk_decision.approved or risk_decision.approval is None:
                decision_trace["outcome"] = "rejected"
                decision_trace["rejection_stage"] = "risk_gate"
                decision_trace["rejection_reasons"] = list(
                    risk_decision.rejection_reasons
                )
                decision_trace["approval"] = {
                    "present": False,
                    "signature_verified": None,
                }
                decision_artifacts.append(decision_trace)
                self.audit.record(
                    "A5",
                    "order_not_submitted",
                    {"reason": "A4 risk gate vetoed", "rejection_reasons": risk_decision.rejection_reasons},
                    run_id=run_id,
                    decision_id=decision_id,
                    timestamp=now,
                )
                continue

            approval_verified = self.risk_gate.verify_approval(
                risk_decision.approval,
                now=now,
            )
            decision_trace["approval"] = {
                "present": True,
                "signature_verified": approval_verified,
                "side": risk_decision.approval.side,
                "units": risk_decision.approval.units,
                "entry_price": risk_decision.approval.entry_price,
                "stop": risk_decision.approval.stop,
                "target": risk_decision.approval.target,
                "expires_at": risk_decision.approval.expires_at.isoformat(),
            }
            entry_fill = fill_model.entry_fill(
                risk_decision.approval,
                frame.iloc[cursor],
                float(instrument_spec.tick_size),
            )
            if entry_fill is None:
                decision_trace["outcome"] = "unfilled"
                decision_trace["rejection_stage"] = "fill_model"
                decision_trace["rejection_reasons"] = ["entry_gap_out"]
                decision_artifacts.append(decision_trace)
                self.audit.record(
                    "A5",
                    "order_not_submitted",
                    {"reason": "entry_gap_out", "fill_model": "gap_out"},
                    run_id=run_id,
                    decision_id=decision_id,
                    timestamp=now,
                )
                continue
            order_times.append(now)
            try:
                order, latency = self._timed(
                    lambda: self.oms.submit(risk_decision.approval, now=now)
                )
            except Exception as error:
                if self.oms.kill_switch_active:
                    decision_trace["outcome"] = "rejected"
                    decision_trace["rejection_stage"] = "execution"
                    decision_trace["rejection_reasons"] = [
                        "operator_kill_switch",
                        f"{type(error).__name__}: {error}",
                    ]
                    decision_artifacts.append(decision_trace)
                    halted_by_kill_switch = True
                    self.audit.record(
                        "A6",
                        "replay_halted_by_operator_kill_switch",
                        {
                            "reason": "operator_kill_switch",
                            "submission_error": type(error).__name__,
                        },
                        run_id=run_id,
                        decision_id=decision_id,
                        timestamp=now,
                    )
                    break
                self.audit.record(
                    "A5",
                    "order_submission_error",
                    {"error_type": type(error).__name__, "error": str(error)},
                    run_id=run_id,
                    decision_id=decision_id,
                    timestamp=now,
                )
                raise
            approved_count += 1
            self.audit.record(
                "A5",
                "order_state",
                order,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )
            decision_trace["execution"] = {
                "state": order.state.value,
                "order_id": order.order_id,
                "side": order.side,
                "units": order.units,
                "filled_units": order.filled_units,
                "average_fill_price": order.average_fill_price,
                "stop_loss": order.stop_loss,
                "take_profit": order.take_profit,
                "fill": None,
            }
            if order.filled_units <= 0 or order.average_fill_price is None:
                decision_trace["outcome"] = "unfilled"
                decision_trace["execution"]["rejection_reason"] = (
                    f"order_state_{order.state.value.lower()}"
                )
                decision_artifacts.append(decision_trace)
                continue

            average_fill_price = float(order.average_fill_price)
            fill_price = quantize_price(
                average_fill_price,
                instrument_spec,
                order.side,
            )
            decision_trace["execution"]["fill"] = {
                "units": order.filled_units,
                "average_fill_price": fill_price,
                "timestamp": now.isoformat(),
            }
            current_bar["stop_loss"] = order.stop_loss
            current_bar["take_profit"] = order.take_profit
            current_bar["markers"].append(
                {
                    "kind": "entry",
                    "decision_id": decision_id,
                    "side": order.side,
                    "price": fill_price,
                    "reason": None,
                }
            )
            self.audit.record(
                "A5",
                "fill",
                {
                    "units": order.filled_units,
                    "average_fill_price": fill_price,
                    "expected_fill_price": risk_decision.approval.entry_price,
                },
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
            )
            slip_event = self.audit.record_slippage(
                expected_price=risk_decision.approval.entry_price,
                actual_price=fill_price,
                side=order.side,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
            )
            slippages.append(slip_event.payload["absolute_slippage"])
            managed_position = exit_supervisor.open_position(
                side=order.side,
                entry_price=fill_price,
                units=order.filled_units,
                stop_price=order.stop_loss,
                target_price=order.take_profit,
                instrument_spec=instrument_spec,
            )
            active_positions.append(
                _ActiveReplayPosition(
                    managed=managed_position,
                    decision_id=decision_id,
                    entry_bar_index=cursor,
                    fill_price=fill_price,
                    average_fill_price=average_fill_price,
                    expected_fill_price=risk_decision.approval.entry_price,
                    target_units=order.units,
                    equity_before=equity,
                    decision_trace=decision_trace,
                )
            )
            advance_positions_through(cursor)
            decision_trace["outcome"] = "executed"
            decision_trace["execution"]["fill"]["expected_price"] = (
                risk_decision.approval.entry_price
            )
            decision_trace["exit"] = {
                "state": "open",
                "reason": None,
                "price": None,
                "timestamp": None,
                "pnl": 0.0,
                "orders": [],
            }
            decision_artifacts.append(decision_trace)

        if not halted_by_kill_switch:
            advance_positions_through(len(frame) - 1)
            for active in list(active_positions):
                action = exit_supervisor.force_close(
                    active.managed,
                    float(frame["close"].iloc[-1]),
                )
                record_exit_actions(active, len(frame) - 1, (action,))

        record_matured_forecasts(len(frame), flush=True)

        if progress_callback is not None:
            progress_callback(
                processed_windows if halted_by_kill_switch else len(cursors),
                len(cursors),
            )
        report = self._performance_report(
            run_id=run_id,
            symbol=symbol,
            initial_equity=self.config.initial_equity,
            final_equity=equity,
            trades=trade_results,
            returns=closed_returns,
            slippages=slippages,
            tca_records=tca_tracker.records,
            approved_count=approved_count,
            bars_processed=processed_windows,
            periods_per_year=self.config.periods_per_year,
            artifacts={
                "bars": bar_artifacts,
                "decisions": decision_artifacts,
            },
        )
        report["halted_by_kill_switch"] = halted_by_kill_switch
        report["gap_report"] = frame.attrs.get("gap_report", {
            "timeframe": self.config.timeframe,
            "bar_timestamp_convention": self.config.bar_timestamp_convention,
            "normalized_to_start": False,
            "row_count": len(frame),
            "gap_count": 0,
            "gaps": [],
        })
        report["strategy_profile"] = frame.attrs.get("strategy_profile")
        self.audit.record(
            "A6",
            "replay_completed",
            report,
            run_id=run_id,
            timestamp=frame.index[-1],
        )
        if not self.audit.verify_chain():
            raise RuntimeError("Audit hash chain verification failed after replay")
        return report

    @staticmethod
    def _timed(function: Callable[[], Any]) -> tuple[Any, float]:
        started = time.perf_counter_ns()
        result = function()
        return result, (time.perf_counter_ns() - started) / 1_000_000

    @staticmethod
    def _performance_report(
        *,
        run_id: str,
        symbol: str,
        initial_equity: float,
        final_equity: float,
        trades: list[dict[str, Any]],
        returns: list[float],
        slippages: list[float],
        tca_records: Iterable[TradeTCARecord | Mapping[str, Any]] = (),
        approved_count: int,
        bars_processed: int,
        periods_per_year: int = 252,
        artifacts: Mapping[str, Any] | None = None,
    ) -> ReplayResult:
        pnls = np.asarray([trade["pnl"] for trade in trades], dtype=float)
        gains = float(pnls[pnls > 0].sum()) if pnls.size else 0.0
        losses = float(-pnls[pnls < 0].sum()) if pnls.size else 0.0
        return_values = np.asarray(returns, dtype=float)
        sharpe = (
            float(
                np.mean(return_values)
                / np.std(return_values, ddof=1)
                * math.sqrt(periods_per_year)
            )
            if return_values.size > 1 and np.std(return_values, ddof=1) > 0
            else 0.0
        )
        equity_curve = np.asarray(
            [initial_equity]
            + [trade["equity_after"] for trade in trades],
            dtype=float,
        )
        running_max = np.maximum.accumulate(equity_curve)
        drawdowns = equity_curve / running_max - 1
        return ReplayResult(
            {
                "run_id": run_id,
                "symbol": symbol,
                "bars_processed": bars_processed,
                "trades": len(trades),
                "approved_orders": approved_count,
                "win_rate": (
                    float(np.count_nonzero(pnls > 0) / pnls.size)
                    if pnls.size
                    else 0.0
                ),
                "profit_factor": gains / losses if losses > 0 else None,
                "sharpe_ratio": sharpe,
                "maximum_drawdown": (
                    float(drawdowns.min()) if drawdowns.size else 0.0
                ),
                "average_slippage": float(np.mean(slippages)) if slippages else 0.0,
                "total_slippage": float(np.sum(slippages)) if slippages else 0.0,
                "tca_metrics": TCATracker.aggregate_records(tca_records),
                "gross_profit": gains,
                "gross_loss": losses,
                "net_pnl": final_equity - initial_equity,
                "initial_equity": initial_equity,
                "final_equity": final_equity,
                "periods_per_year": periods_per_year,
                "trade_results": trades,
            },
            artifacts=artifacts,
        )

    @staticmethod
    def _combine_reports(reports: list[dict[str, Any]]) -> ReplayResult:
        if not reports:
            raise ValueError("At least one replay report is required")
        source_trades = [
            trade for report in reports for trade in report["trade_results"]
        ]
        initial_equity = sum(report["initial_equity"] for report in reports)
        equity = initial_equity
        trades = []
        returns = []
        for source_trade in source_trades:
            trade = dict(source_trade)
            trade["equity_before"] = equity
            equity += trade["pnl"]
            trade["equity_after"] = equity
            returns.append(trade["pnl"] / trade["equity_before"])
            trades.append(trade)
        combined = ReplayRunner._performance_report(
            run_id=",".join(report["run_id"] for report in reports),
            symbol=",".join(report["symbol"] for report in reports),
            initial_equity=initial_equity,
            final_equity=equity,
            trades=trades,
            returns=returns,
            slippages=[
                abs(trade["actual_fill_price"] - trade["expected_fill_price"])
                for trade in trades
            ],
            tca_records=[
                trade["tca"]
                for trade in trades
                if isinstance(trade.get("tca"), Mapping)
            ],
            approved_count=sum(report["approved_orders"] for report in reports),
            bars_processed=sum(report["bars_processed"] for report in reports),
            periods_per_year=reports[0]["periods_per_year"],
            artifacts={
                "bars": [
                    bar
                    for report in reports
                    for bar in getattr(report, "artifacts", {}).get("bars", [])
                ],
                "decisions": [
                    decision
                    for report in reports
                    for decision in getattr(report, "artifacts", {}).get(
                        "decisions",
                        [],
                    )
                ],
            },
        )
        return combined


__all__ = [
    "LiveCycleProvider",
    "ReplayConfig",
    "ReplayResult",
    "ReplayRunner",
    "get_live_cycle_provider",
    "get_soak_cycle_provider",
    "load_market_data",
    "summarize_forecast_for_audit",
]
