"""Reproducible performance, uncertainty, cost-stress, and shock reporting."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


HISTORICAL_SHOCK_WINDOWS = {
    "2008_global_financial_crisis": ("2008-09-01", "2009-03-31"),
    "2020_covid_liquidation": ("2020-02-19", "2020-03-23"),
    "2022_rate_shock": ("2022-03-01", "2022-11-30"),
}


def _finite_returns(values: Sequence[float]) -> np.ndarray:
    returns = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(returns).all():
        raise ValueError("returns must contain only finite values")
    if (returns < -1).any():
        raise ValueError("returns cannot be less than -100%")
    return returns


def net_sharpe(returns: Sequence[float], *, periods_per_year: int = 252) -> float | None:
    values = _finite_returns(returns)
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    if values.size < 2:
        return None
    deviation = float(np.std(values, ddof=1))
    return (
        float(np.mean(values) / deviation * math.sqrt(periods_per_year))
        if deviation > 0
        else None
    )


def maximum_drawdown(returns: Sequence[float]) -> float:
    values = _finite_returns(returns)
    equity = np.cumprod(1 + values)
    if not equity.size:
        return 0.0
    peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    return float(np.max((peaks - equity) / peaks))


def profit_factor(trades: Sequence[Mapping[str, Any]]) -> float | None:
    pnl = np.asarray([float(trade.get("net_pnl", trade.get("pnl", 0.0))) for trade in trades])
    if not np.isfinite(pnl).all():
        raise ValueError("trade P&L values must be finite")
    losses = float(-pnl[pnl < 0].sum())
    gains = float(pnl[pnl > 0].sum())
    return gains / losses if losses > 0 else None


def block_bootstrap_sharpe_ci(
    returns: Sequence[float],
    *,
    periods_per_year: int = 252,
    block_length: int = 5,
    iterations: int = 1000,
    seed: int = 42,
) -> tuple[float, float] | None:
    values = _finite_returns(returns)
    if block_length < 1 or iterations < 1:
        raise ValueError("block_length and iterations must be positive")
    if values.size < 2:
        return None
    rng = np.random.default_rng(seed)
    effective_block_length = min(block_length, values.size)
    number_of_blocks = math.ceil(values.size / effective_block_length)
    estimates = []
    starts = np.arange(values.size)
    for _ in range(iterations):
        chosen = rng.choice(starts, size=number_of_blocks, replace=True)
        sample = np.concatenate(
            [
                values[(start + np.arange(effective_block_length)) % values.size]
                for start in chosen
            ]
        )[: values.size]
        ratio = net_sharpe(sample, periods_per_year=periods_per_year)
        if ratio is not None and math.isfinite(ratio):
            estimates.append(ratio)
    if not estimates:
        return None
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def deflated_sharpe_probability(
    returns: Sequence[float],
    *,
    trials: int = 1,
) -> float | None:
    """Approximate the probability a sample Sharpe exceeds the multiple-test hurdle."""
    values = _finite_returns(returns)
    if trials < 1:
        raise ValueError("trials must be positive")
    if values.size < 3 or np.std(values, ddof=1) == 0:
        return None
    sharpe = float(np.mean(values) / np.std(values, ddof=1))
    n = len(values)
    gamma = 0.5772156649015329
    if trials == 1:
        hurdle = 0.0
    else:
        hurdle = float(
            (1 - gamma) * norm.ppf(1 - 1 / trials)
            + gamma * norm.ppf(1 - 1 / (trials * math.e))
        ) / math.sqrt(n)
    sample_skew = float(skew(values, bias=False))
    sample_kurtosis = float(kurtosis(values, fisher=False, bias=False))
    variance = max(
        1e-12,
        1 - sample_skew * sharpe + (sample_kurtosis - 1) * sharpe * sharpe / 4,
    )
    z_score = (sharpe - hurdle) * math.sqrt(n - 1) / math.sqrt(variance)
    return float(norm.cdf(z_score))


def cost_stress_grid(
    trades: Sequence[Mapping[str, Any]],
) -> list[dict[str, float | int]]:
    """Apply the requested 1x/1.5x/2x spread and 0/1/2 tick cost grid."""
    report = []
    for spread_multiplier in (1.0, 1.5, 2.0):
        for stop_ticks in (0, 1, 2):
            pnl = sum(
                float(trade.get("gross_pnl", trade.get("pnl", 0.0)))
                - float(trade.get("spread_cost", 0.0)) * spread_multiplier
                - float(trade.get("stop_slippage_per_tick", 0.0)) * stop_ticks
                for trade in trades
            )
            report.append({
                "spread_multiplier": spread_multiplier,
                "stop_slippage_ticks": stop_ticks,
                "net_pnl": float(pnl),
                "trades": len(trades),
            })
    return report


def binance_fee_slippage_stress_grid(
    trades: Sequence[Mapping[str, Any]],
    *,
    taker_fee_bps: float = 0.02,
    maker_fee_bps: float = 0.02,
    funding_bps_per_8h: float = 0.0,
    slippage_bps: Sequence[float] = (0.0, 1.0, 2.0),
    funding_settlements: int = 1,
) -> list[dict[str, float | int]]:
    """Stress Binance taker/maker, slippage, and 8-hour funding drag."""
    for fee in (taker_fee_bps, maker_fee_bps, funding_bps_per_8h):
        if not math.isfinite(fee) or fee < 0:
            raise ValueError("Binance fee/funding parameters must be finite and non-negative")
    if funding_settlements < 0:
        raise ValueError("funding_settlements cannot be negative")
    report = []
    for maker in (False, True):
        fee_bps = maker_fee_bps if maker else taker_fee_bps
        for slip_bps in slippage_bps:
            if not math.isfinite(slip_bps) or slip_bps < 0:
                raise ValueError("slippage_bps must be finite and non-negative")
            net_pnl = 0.0
            for trade in trades:
                notional = abs(float(trade.get("notional", trade.get("gross_pnl", 0.0))))
                fee_cost = notional * (2 * fee_bps + slip_bps) / 10_000
                funding_cost = (
                    notional
                    * funding_bps_per_8h
                    / 10_000
                    * funding_settlements
                )
                net_pnl += (
                    float(trade.get("gross_pnl", trade.get("pnl", 0.0)))
                    - fee_cost
                    - funding_cost
                )
            report.append({
                "execution": "maker" if maker else "taker",
                "fee_bps": fee_bps,
                "slippage_bps": float(slip_bps),
                "funding_bps_per_8h": funding_bps_per_8h,
                "funding_settlements": funding_settlements,
                "net_pnl": float(net_pnl),
                "trades": len(trades),
            })
    return report


def _group_breakdown(
    trades: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[float]] = {}
    for trade in trades:
        label = str(trade.get(key, "UNKNOWN"))
        groups.setdefault(label, []).append(
            float(trade.get("net_pnl", trade.get("pnl", 0.0)))
        )
    return {
        label: {
            "trades": len(values),
            "net_pnl": float(sum(values)),
            "win_rate": float(np.mean(np.asarray(values) > 0)),
        }
        for label, values in sorted(groups.items())
    }


def historical_shock_report(
    scenarios: Mapping[str, Sequence[float]],
    *,
    evaluator: Callable[[str, np.ndarray], Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Summarize supplied historical shock-window returns without fabricating data."""
    results: dict[str, dict[str, Any]] = {}
    for name, raw_returns in sorted(scenarios.items()):
        if not name:
            raise ValueError("shock scenario names must be non-empty")
        returns = _finite_returns(raw_returns)
        metrics: dict[str, Any] = {
            "bars": int(returns.size),
            "net_pnl_fraction": float(np.prod(1 + returns) - 1),
            "maximum_drawdown": maximum_drawdown(returns),
            "net_sharpe": net_sharpe(returns),
        }
        if evaluator is not None:
            metrics["replay"] = dict(evaluator(name, returns.copy()))
        results[name] = metrics
    return results


def historical_shock_windows(
    frame: pd.DataFrame,
    *,
    windows: Mapping[str, tuple[str, str]] = HISTORICAL_SHOCK_WINDOWS,
) -> dict[str, pd.DataFrame]:
    """Slice observed OHLCV bars for named historical shock windows."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("historical shock input must be a non-empty DataFrame")
    values = frame.copy()
    if isinstance(values.index, pd.DatetimeIndex):
        timestamps = pd.DatetimeIndex(pd.to_datetime(values.index, utc=True))
    elif "timestamp" in values.columns:
        timestamps = pd.DatetimeIndex(pd.to_datetime(values.pop("timestamp"), utc=True))
    else:
        raise ValueError("shock input needs a datetime index or timestamp column")
    if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
        raise ValueError("shock input timestamps must be unique and increasing")
    values.index = timestamps
    result = {}
    for name, (start_text, end_text) in windows.items():
        start = pd.Timestamp(start_text, tz="UTC")
        end = pd.Timestamp(end_text, tz="UTC") + pd.Timedelta(days=1)
        result[name] = values.loc[(timestamps >= start) & (timestamps < end)].copy()
    return result


def replay_historical_shocks(
    frame: pd.DataFrame,
    replay: Callable[[pd.DataFrame], Mapping[str, Any]],
    *,
    windows: Mapping[str, tuple[str, str]] = HISTORICAL_SHOCK_WINDOWS,
) -> dict[str, dict[str, Any]]:
    """Replay available historical windows and explicitly report absent periods."""
    if not callable(replay):
        raise TypeError("replay must be callable")
    slices = historical_shock_windows(frame, windows=windows)
    results = {}
    for name, sample in slices.items():
        if sample.empty:
            results[name] = {
                "status": "unavailable",
                "reason": "window_not_present_in_input_data",
                "bars": 0,
            }
            continue
        outcome = dict(replay(sample.copy()))
        results[name] = {
            "status": "replayed",
            "bars": len(sample),
            "start": sample.index[0].isoformat(),
            "end": sample.index[-1].isoformat(),
            "result": outcome,
        }
    return results


def five_seed_sensitivity(
    seed_runner: Callable[[int], Sequence[float]],
    *,
    seeds: Sequence[int] = (11, 23, 37, 53, 71),
) -> dict[str, Any]:
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("exactly five distinct seeds are required")
    rows = []
    for seed in seeds:
        returns = _finite_returns(seed_runner(int(seed)))
        rows.append({"seed": int(seed), "net_sharpe": net_sharpe(returns)})
    sharpe_values = [row["net_sharpe"] for row in rows if row["net_sharpe"] is not None]
    return {
        "runs": rows,
        "mean_net_sharpe": (
            float(np.mean(sharpe_values)) if sharpe_values else None
        ),
        "std_net_sharpe": (
            float(np.std(sharpe_values, ddof=1))
            if len(sharpe_values) > 1
            else None
        ),
    }


def build_report(
    returns: Sequence[float],
    *,
    trades: Sequence[Mapping[str, Any]] = (),
    periods_per_year: int = 252,
    bootstrap_iterations: int = 1000,
    seed: int = 42,
    trial_count: int = 1,
    shock_scenarios: Mapping[str, Sequence[float]] | None = None,
    shock_evaluator: Callable[[str, np.ndarray], Mapping[str, Any]] | None = None,
    seed_runner: Callable[[int], Sequence[float]] | None = None,
    shock_frame: pd.DataFrame | None = None,
    shock_replay: Callable[[pd.DataFrame], Mapping[str, Any]] | None = None,
    taker_fee_bps: float = 0.02,
    maker_fee_bps: float = 0.02,
    funding_bps_per_8h: float = 0.0,
    funding_settlements: int = 1,
) -> dict[str, Any]:
    values = _finite_returns(returns)
    trade_rows = tuple(trades)
    mae_values = [float(trade["mae"]) for trade in trade_rows if "mae" in trade]
    mfe_values = [float(trade["mfe"]) for trade in trade_rows if "mfe" in trade]
    result: dict[str, Any] = {
        "observations": int(values.size),
        "net_sharpe": net_sharpe(values, periods_per_year=periods_per_year),
        "net_sharpe_block_bootstrap_95": block_bootstrap_sharpe_ci(
            values,
            periods_per_year=periods_per_year,
            iterations=bootstrap_iterations,
            seed=seed,
        ),
        "deflated_sharpe_probability": deflated_sharpe_probability(
            values,
            trials=trial_count,
        ),
        "profit_factor": profit_factor(trade_rows),
        "maximum_drawdown": maximum_drawdown(values),
        "cost_stress_grid": cost_stress_grid(trade_rows),
        "binance_fee_slippage_stress_grid": binance_fee_slippage_stress_grid(
            trade_rows,
            taker_fee_bps=taker_fee_bps,
            maker_fee_bps=maker_fee_bps,
            funding_bps_per_8h=funding_bps_per_8h,
            funding_settlements=funding_settlements,
        ),
        "session_breakdown": _group_breakdown(trade_rows, "session"),
        "funding_breakdown": _group_breakdown(trade_rows, "funding_session"),
        "regime_breakdown": _group_breakdown(trade_rows, "regime"),
        "average_mae": float(np.mean(mae_values)) if mae_values else None,
        "average_mfe": float(np.mean(mfe_values)) if mfe_values else None,
        "trial_count": trial_count,
    }
    if shock_scenarios is not None:
        result["historical_shock_scenarios"] = historical_shock_report(
            shock_scenarios,
            evaluator=shock_evaluator,
        )
    if shock_frame is not None:
        if shock_replay is None:
            raise ValueError("shock_replay is required when shock_frame is supplied")
        result["historical_shock_replays"] = replay_historical_shocks(
            shock_frame,
            shock_replay,
        )
    if seed_runner is not None:
        result["five_seed_sensitivity"] = five_seed_sensitivity(seed_runner)
    return result
