"""Analytics projections over persisted replay results and audit events."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
import re
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence

from services.audit.audit_service import AuditService

from .models import (
    AgentPerformance,
    AgentPerformanceResponse,
    AnalyticsPoint,
    AnalyticsTrade,
    CostBreakdown,
    DecisionAttribution,
    LatencySummary,
    MonthlyReturn,
    PerformanceMetrics,
    ReturnHistogramBin,
    RunAnalyticsResponse,
)


JsonObject = Mapping[str, Any]
AGENT_COMPONENTS = {
    "Forecaster": "A1",
    "Macro/Regime": "A2",
    "Trigger": "A3",
    "Risk Gate": "A4",
    "OMS/Execution": "A5",
    "Audit": "A6",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return normalized if math.isfinite(normalized) else None


def _timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _record(value: Any) -> JsonObject:
    return value if isinstance(value, Mapping) else {}


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    finite = [value for value in values if math.isfinite(value)]
    return {
        "count": len(finite),
        "mean": mean(finite) if finite else None,
        "median": _percentile(finite, 50),
        "p95": _percentile(finite, 95),
        "minimum": min(finite) if finite else None,
        "maximum": max(finite) if finite else None,
    }


def _trade_tca(trade: JsonObject) -> JsonObject:
    return _record(trade.get("tca"))


def _trade_return(trade: JsonObject) -> float | None:
    value = _number(trade.get("return"))
    if value is not None:
        return value
    pnl = _number(trade.get("pnl"))
    equity_before = _number(trade.get("equity_before"))
    if pnl is None or equity_before is None or equity_before <= 0:
        return None
    return pnl / equity_before


def _histogram(values: Sequence[float], bins: int = 20) -> list[ReturnHistogramBin]:
    if not values:
        return []
    low, high = min(values), max(values)
    if low == high:
        width = max(abs(low) * 0.1, 0.0001)
        low -= width / 2
        high += width / 2
    step = (high - low) / bins
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, max(0, int((value - low) / step)))
        counts[index] += 1
    return [
        ReturnHistogramBin(
            lower=low + index * step,
            upper=low + (index + 1) * step,
            count=count,
        )
        for index, count in enumerate(counts)
    ]


def _ratio_stats(values: Sequence[float], periods_per_year: float) -> tuple[float | None, float | None]:
    if len(values) < 2:
        return None, None
    center = mean(values)
    volatility = pstdev(values)
    sharpe = center / volatility * math.sqrt(periods_per_year) if volatility else None
    downside = [min(value, 0.0) for value in values]
    downside_deviation = math.sqrt(mean(value * value for value in downside))
    sortino = (
        center / downside_deviation * math.sqrt(periods_per_year)
        if downside_deviation
        else None
    )
    return sharpe, sortino


def build_run_analytics(
    *,
    run_id: str,
    record: JsonObject,
    offset: int = 0,
    limit: int = 100,
    side: str | None = None,
    winning: bool | None = None,
    symbol: str | None = None,
) -> RunAnalyticsResponse:
    result = _record(record.get("result"))
    trade_values = result.get("trade_results")
    all_trades = [
        item for item in trade_values if isinstance(item, Mapping)
    ] if isinstance(trade_values, list) else []
    all_trades.sort(
        key=lambda item: (
            _timestamp(item.get("exit_timestamp"))
            or datetime.max.replace(tzinfo=timezone.utc)
        )
    )
    matching = []
    for trade in all_trades:
        if side and str(trade.get("side", "")).lower() != side:
            continue
        if symbol and str(trade.get("symbol", "")).casefold() != symbol.casefold():
            continue
        pnl = _number(trade.get("pnl"))
        if winning is not None:
            if pnl is None or (pnl > 0) != winning:
                continue
        matching.append(trade)

    returns = [
        value
        for trade in all_trades
        if (value := _trade_return(trade)) is not None
    ]
    initial_equity = _number(result.get("initial_equity"))
    final_equity = _number(result.get("final_equity"))
    if final_equity is None and initial_equity is not None:
        pnl_total = sum(_number(trade.get("pnl")) or 0.0 for trade in all_trades)
        final_equity = initial_equity + pnl_total
    total_return = (
        final_equity / initial_equity - 1
        if initial_equity is not None and final_equity is not None and initial_equity > 0
        else None
    )

    bars_value = record.get("_bars")
    bars = [item for item in bars_value if isinstance(item, Mapping)] if isinstance(bars_value, list) else []
    bar_times = [
        value
        for bar in bars
        if (value := _timestamp(bar.get("timestamp"))) is not None
    ]
    points: list[AnalyticsPoint] = []
    drawdown_points: list[AnalyticsPoint] = []
    if initial_equity is not None:
        start_time = min(bar_times) if bar_times else (
            _timestamp(all_trades[0].get("exit_timestamp")) if all_trades else None
        )
        equity = initial_equity
        peak = initial_equity
        if start_time is not None:
            points.append(AnalyticsPoint(timestamp=start_time, value=equity))
            drawdown_points.append(
                AnalyticsPoint(timestamp=start_time, value=0.0)
            )
        for trade in all_trades:
            trade_time = _timestamp(trade.get("exit_timestamp"))
            pnl = _number(trade.get("pnl"))
            if trade_time is None or pnl is None:
                continue
            equity += pnl
            peak = max(peak, equity)
            points.append(AnalyticsPoint(timestamp=trade_time, value=equity))
            drawdown_points.append(
                AnalyticsPoint(
                    timestamp=trade_time,
                    value=equity / peak - 1 if peak else 0.0,
                )
            )

    periods_per_year = _number(result.get("periods_per_year")) or 252.0
    sharpe_ratio, sortino_ratio = _ratio_stats(returns, periods_per_year)
    volatility = (
        pstdev(returns) * math.sqrt(periods_per_year)
        if len(returns) > 1
        else None
    )
    running_values = [point.value for point in drawdown_points]
    max_drawdown = min(running_values) if running_values else None
    pnls = [
        value
        for trade in all_trades
        if (value := _number(trade.get("pnl"))) is not None
    ]
    gains = sum(value for value in pnls if value > 0)
    losses = -sum(value for value in pnls if value < 0)
    total_notional = sum(
        _number(_trade_tca(trade).get("benchmark_notional_usd")) or 0.0
        for trade in all_trades
    )
    average_equity = (
        (initial_equity + final_equity) / 2
        if initial_equity is not None and final_equity is not None
        else None
    )
    turnover = (
        total_notional / average_equity
        if average_equity is not None and average_equity > 0 and total_notional
        else None
    )
    annualized_return = None
    if (
        total_return is not None
        and len(bar_times) > 1
        and (duration_days := (max(bar_times) - min(bar_times)).total_seconds() / 86_400)
        >= 1
        and total_return > -1
    ):
        annualized_return = (1 + total_return) ** (365.25 / duration_days) - 1

    rolling_sharpe: list[AnalyticsPoint] = []
    rolling_sortino: list[AnalyticsPoint] = []
    window = 20
    trade_times = [
        _timestamp(trade.get("exit_timestamp"))
        for trade in all_trades
    ]
    for index in range(1, len(returns)):
        start = max(0, index - window + 1)
        sample = returns[start : index + 1]
        sharpe, sortino = _ratio_stats(sample, periods_per_year)
        timestamp = trade_times[index]
        if timestamp is None:
            continue
        if sharpe is not None:
            rolling_sharpe.append(AnalyticsPoint(timestamp=timestamp, value=sharpe))
        if sortino is not None:
            rolling_sortino.append(AnalyticsPoint(timestamp=timestamp, value=sortino))

    monthly_values: dict[tuple[int, int], list[float]] = defaultdict(list)
    for trade in all_trades:
        trade_time = _timestamp(trade.get("exit_timestamp"))
        trade_return = _trade_return(trade)
        if trade_time is not None and trade_return is not None:
            monthly_values[(trade_time.year, trade_time.month)].append(trade_return)
    monthly_returns = [
        MonthlyReturn(
            year=year,
            month=month,
            return_fraction=math.prod(1 + value for value in values) - 1,
        )
        for (year, month), values in sorted(monthly_values.items())
    ]

    taken = [
        item for item in record.get("_decisions", [])
        if isinstance(item, Mapping) and item.get("outcome") == "executed"
    ]
    vetoed = [
        item for item in record.get("_decisions", [])
        if isinstance(item, Mapping) and item.get("outcome") == "rejected"
    ]
    taken_pnls = [
        _number(trade.get("pnl"))
        for trade in all_trades
        if _number(trade.get("pnl")) is not None
    ]
    attribution = [
        DecisionAttribution(
            category="taken",
            decision_count=len(taken),
            trade_count=len(taken_pnls),
            realized_pnl=sum(taken_pnls) if taken_pnls else 0.0,
            win_rate=(
                sum(value > 0 for value in taken_pnls) / len(taken_pnls)
                if taken_pnls
                else None
            ),
            counterfactual_win_rate=None,
        ),
        DecisionAttribution(
            category="vetoed",
            decision_count=len(vetoed),
            trade_count=0,
            realized_pnl=None,
            win_rate=None,
            counterfactual_win_rate=None,
        ),
    ]

    tca_records = [_trade_tca(trade) for trade in all_trades]
    tca_records = [
        tca for tca in tca_records if _number(tca.get("total_is_usd")) is not None
    ]
    costs = CostBreakdown(
        spread_usd=None,
        commission_usd=(
            sum(_number(tca.get("explicit_fees_usd")) or 0.0 for tca in tca_records)
            if tca_records
            else None
        ),
        slippage_usd=(
            sum(_number(tca.get("execution_cost_usd")) or 0.0 for tca in tca_records)
            if tca_records
            else None
        ),
        delay_cost_usd=(
            sum(_number(tca.get("delay_cost_usd")) or 0.0 for tca in tca_records)
            if tca_records
            else None
        ),
        opportunity_cost_usd=(
            sum(_number(tca.get("opportunity_cost_usd")) or 0.0 for tca in tca_records)
            if tca_records
            else None
        ),
        total_is_usd=(
            sum(_number(tca.get("total_is_usd")) or 0.0 for tca in tca_records)
            if tca_records
            else None
        ),
        not_instrumented=["spread-only cost", "vetoed-trade counterfactual P&L"],
    )

    table_trades = []
    for trade in matching[offset : offset + limit]:
        tca = _trade_tca(trade)
        table_trades.append(
            AnalyticsTrade(
                decision_id=str(trade.get("decision_id", "")),
                symbol=str(trade.get("symbol", "")),
                side=str(trade.get("side", "")),
                units=_number(trade.get("units")) or 0.0,
                pnl=_number(trade.get("pnl")) or 0.0,
                return_fraction=_trade_return(trade),
                exit_timestamp=_timestamp(trade.get("exit_timestamp")),
                exit_reason=(
                    str(trade["exit_reason"])
                    if trade.get("exit_reason") is not None
                    else None
                ),
                commission_usd=_number(tca.get("explicit_fees_usd")),
                slippage_usd=_number(tca.get("execution_cost_usd")),
            )
        )

    metrics = PerformanceMetrics(
        total_return=total_return,
        annualized_return=annualized_return,
        volatility=volatility,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        max_drawdown=max_drawdown,
        win_rate=(
            sum(value > 0 for value in pnls) / len(pnls)
            if pnls
            else None
        ),
        profit_factor=gains / losses if losses > 0 else None,
        expectancy=mean(pnls) if pnls else None,
        turnover=turnover,
        total_pnl=sum(pnls) if pnls else _number(result.get("net_pnl")),
        trade_count=len(all_trades),
    )
    return RunAnalyticsResponse(
        run_id=run_id,
        updated_at=_timestamp(record.get("updated_at")) or datetime.now(timezone.utc),
        metrics=metrics,
        equity_curve=points,
        drawdown_curve=drawdown_points,
        return_histogram=_histogram(returns),
        rolling_sharpe=rolling_sharpe,
        rolling_sortino=rolling_sortino,
        monthly_returns=monthly_returns,
        attribution=attribution,
        costs=costs,
        total_trades=len(all_trades),
        matching_trades=len(matching),
        offset=offset,
        limit=limit,
        trades=table_trades,
    )


def _audit_events(path: Path) -> tuple[str, tuple[Any, ...] | None, int | None]:
    if not path.is_file():
        return "unavailable", None, None
    try:
        audit = AuditService(path)
    except OSError:
        return "unavailable", None, None
    except ValueError as error:
        match = re.search(r"line (\d+)", str(error))
        return "broken", None, int(match.group(1)) if match else None
    events = audit.events
    return ("intact" if audit.verify_chain() else "broken"), events, None


def _latency_summary(events: Sequence[Any]) -> LatencySummary:
    values = [
        value
        for event in events
        if (value := _number(event.latency_ms)) is not None
    ]
    return LatencySummary(
        sample_count=len(values),
        p50_ms=_percentile(values, 50),
        p95_ms=_percentile(values, 95),
        p99_ms=_percentile(values, 99),
    )


def build_agent_performance(
    *,
    run_id: str,
    updated_at: datetime,
    audit_path: Path,
    bars: Sequence[JsonObject],
    decisions: Sequence[JsonObject],
    trades: Sequence[JsonObject],
) -> AgentPerformanceResponse:
    chain_status, audit_events, broken_line = _audit_events(audit_path)
    events = audit_events or ()
    bars_by_index = {
        int(index): bar
        for bar in bars
        if (index := _number(bar.get("index"))) is not None
    }
    trades_by_decision = {
        str(trade.get("decision_id")): trade
        for trade in trades
        if trade.get("decision_id") is not None
    }

    forecast_errors: list[float] = []
    direction_hits: list[bool] = []
    conformal_hits: list[bool] = []
    interval_widths: list[float] = []
    path_dispersions: list[float] = []
    for decision in decisions:
        bar_index = _number(decision.get("bar_index"))
        start_bar = bars_by_index.get(int(bar_index) - 1) if bar_index is not None else None
        entry = _number(start_bar.get("close")) if start_bar else None
        forecaster = _record(decision.get("forecaster"))
        uncertainty = _record(forecaster.get("uncertainty"))
        dispersion = _number(uncertainty.get("terminal_return_std"))
        if dispersion is not None:
            path_dispersions.append(dispersion)
        raw_bands = forecaster.get("bands")
        if entry is None or entry <= 0 or not isinstance(raw_bands, list):
            continue
        for raw_band in raw_bands:
            band = _record(raw_band)
            horizon = _number(band.get("horizon"))
            median_price = _number(band.get("q50_price"))
            if horizon is None or median_price is None:
                continue
            actual_bar = bars_by_index.get(int(bar_index) + int(horizon) - 1) if bar_index is not None else None
            actual = _number(actual_bar.get("close")) if actual_bar else None
            if actual is None:
                continue
            predicted_return = median_price / entry - 1
            actual_return = actual / entry - 1
            forecast_errors.append(predicted_return - actual_return)
            direction_hits.append((predicted_return >= 0) == (actual_return >= 0))
            lower = _number(band.get("conformal_lower_price"))
            upper = _number(band.get("conformal_upper_price"))
            if lower is not None and upper is not None:
                conformal_hits.append(lower <= actual <= upper)
                interval_widths.append(upper - lower)

    regime_counts = Counter(
        str(bar.get("regime_label"))
        for bar in bars
        if bar.get("regime_label") is not None
    )
    entropies = [
        value
        for bar in bars
        if (value := _number(bar.get("permutation_entropy"))) is not None
    ]
    efficiencies = [
        value
        for bar in bars
        if (value := _number(bar.get("efficiency_ratio"))) is not None
    ]
    if not efficiencies:
        efficiencies = [
            value
            for decision in decisions
            if (value := _number(_record(decision.get("trigger")).get("efficiency_ratio"))) is not None
        ]
    blackout_count = sum(
        _record(decision.get("macro")).get("blackout_active") is True
        for decision in decisions
    )

    generated = [
        decision for decision in decisions
        if _record(decision.get("trigger")).get("setup_identified") is True
    ]
    executed = [
        decision for decision in decisions
        if decision.get("outcome") == "executed"
    ]
    executed_trades = [
        trade
        for decision in executed
        if (trade := trades_by_decision.get(str(decision.get("decision_id")))) is not None
    ]
    predicted_edges = [
        value
        for decision in generated
        if (value := _number(_record(decision.get("trigger")).get("net_alpha"))) is not None
    ]
    realized_edges = []
    for trade in executed_trades:
        pnl = _number(trade.get("pnl"))
        notional = _number(_trade_tca(trade).get("benchmark_notional_usd"))
        if pnl is not None and notional is not None and notional > 0:
            realized_edges.append(pnl / notional)

    risk_decisions = [
        _record(decision.get("risk_gate"))
        for decision in decisions
        if _record(decision.get("risk_gate")).get("evaluated") is True
    ]
    risk_approvals = sum(item.get("approved") is True for item in risk_decisions)
    risk_rejections = sum(item.get("approved") is False for item in risk_decisions)
    rejection_reasons = Counter(
        str(reason)
        for item in risk_decisions
        for reason in item.get("rejection_reasons", [])
        if isinstance(reason, str)
    )
    near_limit_count = 0
    for item in risk_decisions:
        checks = item.get("checks")
        if not isinstance(checks, list):
            continue
        for raw_check in checks:
            check = _record(raw_check)
            measured = _number(check.get("measured"))
            limit_value = _number(check.get("limit"))
            if (
                measured is not None
                and limit_value not in (None, 0)
                and abs(measured) / abs(limit_value) >= 0.8
            ):
                near_limit_count += 1
    unknown_orders = sum(
        _record(decision.get("execution")).get("state") == "Unknown"
        for decision in decisions
    )
    approved_orders = sum(
        _record(decision.get("risk_gate")).get("approved") is True
        for decision in decisions
    )
    execution_slippage = [
        value
        for trade in trades
        if (value := _number(_trade_tca(trade).get("execution_slippage_bps"))) is not None
    ]

    agent_metrics: list[AgentPerformance] = []
    events_by_component = {
        component: [event for event in events if event.component == component]
        for component in AGENT_COMPONENTS.values()
    }
    for agent_name, component in AGENT_COMPONENTS.items():
        component_events = events_by_component[component]
        metrics: dict[str, Any]
        missing: list[str] = [
            "agent call counts",
            "error counts",
            "timeout counts",
        ]
        if agent_name == "Forecaster":
            metrics = {
                "directional_hit_rate": (
                    sum(direction_hits) / len(direction_hits)
                    if direction_hits
                    else None
                ),
                "forecast_observations": len(forecast_errors),
                "return_mae": (
                    mean(abs(value) for value in forecast_errors)
                    if forecast_errors
                    else None
                ),
                "return_rmse": (
                    math.sqrt(mean(value * value for value in forecast_errors))
                    if forecast_errors
                    else None
                ),
                "conformal_coverage": (
                    sum(conformal_hits) / len(conformal_hits)
                    if conformal_hits
                    else None
                ),
                "conformal_samples": len(conformal_hits),
                "conformal_sharpness": (
                    mean(interval_widths) if interval_widths else None
                ),
                "path_dispersion": (
                    _distribution(path_dispersions) if path_dispersions else None
                ),
                "seed_sensitivity_std": None,
            }
            missing.extend(
                [
                    "conformal coverage when no calibrated intervals exist",
                    "seed sensitivity without matched seed runs",
                ]
            )
        elif agent_name == "Macro/Regime":
            metrics = {
                "time_in_regime": dict(regime_counts),
                "permutation_entropy": _distribution(entropies),
                "efficiency_ratio": _distribution(efficiencies),
                "blackout_count": blackout_count,
                "counterfactual_blocked_trade_win_rate": None,
            }
            missing.append("counterfactual blocked-trade outcomes")
        elif agent_name == "Trigger":
            taken_trades = [
                _number(trade.get("pnl"))
                for trade in executed_trades
                if _number(trade.get("pnl")) is not None
            ]
            metrics = {
                "signals_generated": len(generated),
                "signals_taken": len(executed),
                "win_rate": (
                    sum(value > 0 for value in taken_trades) / len(taken_trades)
                    if taken_trades
                    else None
                ),
                "average_predicted_net_edge": (
                    mean(predicted_edges) if predicted_edges else None
                ),
                "average_realized_net_edge": (
                    mean(realized_edges) if realized_edges else None
                ),
            }
        elif agent_name == "Risk Gate":
            metrics = {
                "approvals": risk_approvals,
                "rejections": risk_rejections,
                "rejections_by_reason": dict(rejection_reasons),
                "near_limit_events": near_limit_count,
                "sizing_multipliers": None,
            }
            missing.append("sizing multiplier history")
        elif agent_name == "OMS/Execution":
            metrics = {
                "fill_rate": (
                    len(executed) / approved_orders if approved_orders else None
                ),
                "unknown_orders": unknown_orders,
                "average_execution_slippage_bps": (
                    mean(execution_slippage) if execution_slippage else None
                ),
                "reconciliation_mismatches": None,
            }
            missing.append("reconciliation mismatch audit events")
        else:
            metrics = {
                "audit_chain_status": chain_status,
                "event_count": len(component_events) if audit_events is not None else None,
                "last_verified_at": (
                    max((event.timestamp for event in events), default=None)
                    if audit_events is not None
                    else None
                ),
            }
            missing.append("audit service write-latency instrumentation")
        agent_metrics.append(
            AgentPerformance(
                agent=agent_name,
                call_count=None,
                error_count=None,
                timeout_count=None,
                latency=_latency_summary(component_events),
                metrics=metrics,
                not_instrumented=missing,
            )
        )

    return AgentPerformanceResponse(
        run_id=run_id,
        updated_at=updated_at,
        audit_chain_status=chain_status,
        audit_event_count=len(events) if audit_events is not None else None,
        audit_first_broken_line=broken_line,
        agents=agent_metrics,
    )


def load_run_artifacts(run_directory: Path) -> tuple[list[JsonObject], list[JsonObject]]:
    def load(section: str) -> list[JsonObject]:
        path = run_directory / f"{section}.json"
        if not path.is_file():
            return []
        import json

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        values = payload.get(section) if isinstance(payload, dict) else None
        if not isinstance(values, list):
            raise ValueError(f"Persisted {section} artifact is invalid")
        return [item for item in values if isinstance(item, Mapping)]

    return load("bars"), load("decisions")


def comparison_metrics(
    response: RunAnalyticsResponse,
) -> PerformanceMetrics:
    return response.metrics


__all__ = [
    "AGENT_COMPONENTS",
    "build_agent_performance",
    "build_run_analytics",
    "comparison_metrics",
    "load_run_artifacts",
]
