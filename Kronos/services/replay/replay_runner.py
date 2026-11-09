"""Historical bar-by-bar replay for the A1-A6 trading pipeline."""

from __future__ import annotations

import math
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from services.agents.macro_agent import MacroAgent, MacroAssessment
from services.agents.trigger_agent import TriggerDecision, evaluate_trade_setup
from services.audit.audit_service import AuditService
from services.execution.oms import (
    BrokerPosition,
    MockBroker,
    OrderManagementSystem,
    OrderState,
)
from services.risk.risk_gate import EventBlackout, RiskContext, RiskDecision, RiskGate


TIMESTAMP_COLUMNS = ("timestamps", "timestamp", "datetime", "date")
FEATURE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")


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


@dataclass(frozen=True)
class ReplayConfig:
    lookback: int = 400
    pred_len: int = 120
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
    periods_per_year: int = 252
    structure_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lookback < 1 or self.pred_len < 1:
            raise ValueError("lookback and pred_len must be positive")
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
        ):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.initial_equity <= 0 or self.contract_value <= 0:
            raise ValueError("initial_equity and contract_value must be positive")
        if not 0 < self.risk_pct <= 1:
            raise ValueError("risk_pct must be in (0, 1]")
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
            )
        ):
            raise ValueError("Costs and slippage limits cannot be negative")
        if self.minimum_risk_reward <= 0 or self.periods_per_year < 1:
            raise ValueError("minimum_risk_reward and periods_per_year must be positive")
        if not isinstance(self.market_spread_normal, bool):
            raise ValueError("market_spread_normal must be boolean")


MacroEventsProvider = Callable[
    [datetime, pd.DataFrame],
    Iterable[Mapping[str, Any]],
]
TriggerEvaluator = Callable[..., TriggerDecision]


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
        self.forecaster = forecaster
        self.macro_agent = macro_agent
        self.risk_gate = risk_gate
        self.oms = oms
        self.audit = audit_service
        self.config = config or ReplayConfig()
        self.macro_events_provider = macro_events_provider
        self.trigger_evaluator = trigger_evaluator

    def run(
        self,
        source: str | Path | pd.DataFrame,
        *,
        symbol: str | None = None,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Replay a CSV or frame and return trade-level performance metrics."""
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
                )
                for path in files
            ]
            return self._combine_reports(reports)
        return self._run_frame(
            load_market_data(source),
            symbol=symbol or (source_path.stem if source_path else "REPLAY"),
            start=start,
            end=end,
        )

    def _run_frame(
        self,
        frame: pd.DataFrame,
        *,
        symbol: str,
        start: datetime | str | None,
        end: datetime | str | None,
    ) -> dict[str, Any]:
        if start is not None:
            frame = frame.loc[frame.index >= _utc_timestamp(start)]
        if end is not None:
            frame = frame.loc[frame.index <= _utc_timestamp(end)]
        if len(frame) < self.config.lookback + self.config.pred_len:
            raise ValueError(
                "Replay requires at least lookback + pred_len rows after date filtering"
            )

        run_id = uuid.uuid4().hex
        config_dict = asdict(self.config)
        self.audit.record(
            "A6",
            "replay_started",
            {
                "symbol": symbol,
                "rows": len(frame),
                "config": config_dict,
                "forecaster": type(self.forecaster).__name__,
            },
            run_id=run_id,
            timestamp=frame.index[0],
        )
        equity = self.config.initial_equity
        peak_equity = equity
        daily_pnl_by_date: dict[Any, float] = {}
        closed_returns: list[float] = []
        order_times: deque[datetime] = deque()
        trade_results: list[dict[str, Any]] = []
        slippages: list[float] = []
        approved_count = 0
        self.oms.reconcile_once()

        final_cursor = len(frame) - self.config.pred_len + 1
        for cursor in range(self.config.lookback, final_cursor):
            history = frame.iloc[cursor - self.config.lookback : cursor]
            future = frame.iloc[cursor : cursor + self.config.pred_len]
            now = _utc_datetime(future.index[0])
            decision_id = f"{run_id}:{symbol}:{cursor}"
            x_ts = pd.Series(history.index, index=history.index, name="timestamps")
            y_ts = pd.Series(future.index, index=future.index, name="timestamps")

            forecast, latency = self._timed(
                lambda: self.forecaster.forecast(
                    bars_df=history.copy(),
                    x_ts=x_ts,
                    y_ts=y_ts,
                    pred_len=self.config.pred_len,
                )
            )
            self.audit.record(
                "A1",
                "forecast",
                forecast,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )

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

            trigger_decision, latency = self._timed(
                lambda: self.trigger_evaluator(
                    forecast,
                    macro,
                    history,
                    spread=self.config.spread,
                    commission=self.config.commission,
                    slippage=self.config.slippage,
                    market_spread_normal=self.config.market_spread_normal,
                    max_spread=self.config.max_spread,
                    minimum_risk_reward=self.config.minimum_risk_reward,
                    structure_options=dict(self.config.structure_options),
                )
            )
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
                self.audit.record(
                    "A4",
                    "risk_veto",
                    {
                        "approved": False,
                        "rejection_reasons": [
                            "trigger_not_approved",
                            *trigger_decision.rejection_reasons,
                        ],
                        "hmac_signature": None,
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
                continue

            while order_times and (now - order_times[0]).total_seconds() >= 60:
                order_times.popleft()
            historical_returns = (
                history["close"].pct_change().dropna().to_numpy(dtype=float)
            )
            if historical_returns.size == 0:
                historical_returns = np.asarray([0.0])
            event_blackouts = (
                (EventBlackout(now, now),) if macro.blackout_active else ()
            )
            risk_context = RiskContext(
                equity=equity,
                daily_pnl=daily_pnl_by_date.get(now.date(), 0.0),
                peak_equity=peak_equity,
                open_positions=len(self.oms.positions),
                orders_last_minute=len(order_times),
                reference_price=float(history["close"].iloc[-1]),
                now=now,
                event_blackouts=event_blackouts,
                portfolio_returns=tuple(float(item) for item in historical_returns),
            )
            risk_decision, latency = self._timed(
                lambda: self.risk_gate.evaluate(
                    trigger_decision.proposal,
                    risk_context,
                    decision_id=decision_id,
                    symbol=symbol,
                    risk_pct=self.config.risk_pct,
                    contract_value=self.config.contract_value,
                    max_slippage=self.config.max_slippage,
                )
            )
            self.audit.record(
                "A4",
                "risk_approval" if risk_decision.approved else "risk_veto",
                risk_decision,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=now,
                latency_ms=latency,
            )
            if not risk_decision.approved or risk_decision.approval is None:
                self.audit.record(
                    "A5",
                    "order_not_submitted",
                    {"reason": "A4 risk gate vetoed", "rejection_reasons": risk_decision.rejection_reasons},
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
            if order.state is not OrderState.FILLED or order.average_fill_price is None:
                continue

            fill_price = order.average_fill_price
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
            exit_price, exit_index = self._simulate_exit(
                future,
                side=order.side,
                stop=order.stop_loss,
                target=order.take_profit,
            )
            adverse_exit_slippage = (
                self.config.exit_slippage_per_unit
                if order.side == "short"
                else -self.config.exit_slippage_per_unit
            )
            realized_exit_price = exit_price + adverse_exit_slippage
            side_multiplier = 1.0 if order.side == "long" else -1.0
            gross_pnl = (
                (realized_exit_price - fill_price)
                * side_multiplier
                * order.units
                * self.config.contract_value
            )
            fees = 2 * self.config.commission_per_unit * order.units
            pnl = gross_pnl - fees
            return_fraction = pnl / equity
            equity_before = equity
            equity += pnl
            peak_equity = max(peak_equity, equity)
            daily_pnl_by_date[now.date()] = (
                daily_pnl_by_date.get(now.date(), 0.0) + pnl
            )
            closed_returns.append(return_fraction)
            trade = {
                "decision_id": decision_id,
                "symbol": symbol,
                "side": order.side,
                "units": order.units,
                "expected_fill_price": risk_decision.approval.entry_price,
                "actual_fill_price": fill_price,
                "exit_price": realized_exit_price,
                "exit_timestamp": future.index[exit_index],
                "pnl": pnl,
                "return": return_fraction,
                "equity_before": equity_before,
                "equity_after": equity,
                "exit_reason": (
                    "stop"
                    if exit_price == order.stop_loss
                    else "target"
                    if exit_price == order.take_profit
                    else "horizon_end"
                ),
            }
            trade_results.append(trade)
            self.audit.record(
                "A6",
                "trade_outcome",
                trade,
                run_id=run_id,
                decision_id=decision_id,
                timestamp=future.index[exit_index],
            )
            broker_position = next(
                (
                    position
                    for position in self.oms.broker.list_positions()
                    if position.symbol == symbol
                ),
                None,
            )
            if broker_position is not None:
                self.oms.broker.flatten_position(broker_position)
                self.oms.reconcile_once()
                self.audit.record(
                    "A5",
                    "position_closed",
                    {"symbol": symbol, "decision_id": decision_id},
                    run_id=run_id,
                    decision_id=decision_id,
                    timestamp=future.index[exit_index],
                )

        report = self._performance_report(
            run_id=run_id,
            symbol=symbol,
            initial_equity=self.config.initial_equity,
            final_equity=equity,
            trades=trade_results,
            returns=closed_returns,
            slippages=slippages,
            approved_count=approved_count,
            bars_processed=max(0, final_cursor - self.config.lookback),
            periods_per_year=self.config.periods_per_year,
        )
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
    def _simulate_exit(
        future: pd.DataFrame,
        *,
        side: str,
        stop: float,
        target: float,
    ) -> tuple[float, int]:
        for index, (_, bar) in enumerate(future.iterrows()):
            stop_hit = bar["low"] <= stop if side == "long" else bar["high"] >= stop
            target_hit = bar["high"] >= target if side == "long" else bar["low"] <= target
            if stop_hit:
                return float(stop), index
            if target_hit:
                return float(target), index
        return float(future["close"].iloc[-1]), len(future) - 1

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
        approved_count: int,
        bars_processed: int,
        periods_per_year: int = 252,
    ) -> dict[str, Any]:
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
        return {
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
            "maximum_drawdown": float(drawdowns.min()) if drawdowns.size else 0.0,
            "average_slippage": (
                float(np.mean(slippages)) if slippages else 0.0
            ),
            "total_slippage": float(np.sum(slippages)) if slippages else 0.0,
            "gross_profit": gains,
            "gross_loss": losses,
            "net_pnl": final_equity - initial_equity,
            "initial_equity": initial_equity,
            "final_equity": final_equity,
            "periods_per_year": periods_per_year,
            "trade_results": trades,
        }

    @staticmethod
    def _combine_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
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
            approved_count=sum(report["approved_orders"] for report in reports),
            bars_processed=sum(report["bars_processed"] for report in reports),
            periods_per_year=reports[0]["periods_per_year"],
        )
        return combined


__all__ = ["ReplayConfig", "ReplayRunner", "load_market_data"]
