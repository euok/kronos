"""Deterministic market-structure detection and trade-trigger gating."""

from __future__ import annotations

import math
from math import ceil
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from .macro_agent import (
    ENTROPY_BLOCK_THRESHOLD,
    MacroAssessment,
    calculate_kaufman_efficiency_ratio,
    calculate_permutation_entropy,
    calculate_regime_permission_multiplier,
)
from services.instruments import InstrumentSpec, quantize_price
from services.forecaster_service import path_trade_metrics


Side = Literal["long", "short"]
REQUIRED_OHLC = ("open", "high", "low", "close")


@dataclass(frozen=True)
class SwingPoint:
    index: int
    timestamp: Any
    price: float
    kind: Literal["high", "low"]


@dataclass(frozen=True)
class OrderBlock:
    side: Side
    index: int
    timestamp: Any
    low: float
    high: float
    invalidation_level: float


@dataclass(frozen=True)
class LiquiditySweep:
    side: Side
    index: int
    timestamp: Any
    level: float
    wick_extreme: float


@dataclass(frozen=True)
class FairValueGap:
    side: Side
    index: int
    timestamp: Any
    low: float
    high: float


@dataclass(frozen=True)
class MarketStructureSetup:
    side: Side
    entry_zone: tuple[float, float]
    invalidation_level: float
    target_level: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class TradeProposal:
    side: Side
    entry_zone: tuple[float, float]
    invalidation_level: float
    target_level: float
    risk_reward_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the proposal's approved fields."""
        return asdict(self)


@dataclass(frozen=True)
class TriggerDecision:
    approved: bool
    proposal: TradeProposal | None
    rejection_reasons: tuple[str, ...]
    kronos_edge: float
    round_trip_cost: float
    macro_adjusted_confidence: float
    normalized_entropy: float = 0.0
    efficiency_ratio: float = 1.0
    regime_multiplier: float = 1.0
    sigma_alpha: float = 0.0
    net_alpha: float = 0.0
    net_edge_threshold: float = 0.0
    permutation_entropy: float = 0.0
    regime_label: str = "ELEVATED"
    risk_unit: float = 0.0
    p_T: float | None = None
    p_S: float | None = None
    p_H: float | None = None
    ev_net_fraction: float | None = None
    se_mc: float | None = None
    p_T_wilson_lower_95: float | None = None
    ev_unit: str = "fraction_of_entry_price"
    volatility_multiplier: float = 1.0
    calibration_state: str = "GREEN"
    calibration_multiplier: float = 1.0


def quantize_trade_proposal(
    proposal: TradeProposal,
    spec: InstrumentSpec,
    *,
    minimum_risk_reward: float = 0.0,
) -> TradeProposal:
    """Quantize entry and protective levels, preserving valid trade geometry."""
    if not isinstance(proposal, TradeProposal):
        raise TypeError("proposal must be a TradeProposal")
    if not isinstance(spec, InstrumentSpec):
        raise TypeError("spec must be an InstrumentSpec")
    if proposal.side not in ("long", "short"):
        raise ValueError("Proposal side must be 'long' or 'short'")
    if not math.isfinite(minimum_risk_reward) or minimum_risk_reward < 0:
        raise ValueError("minimum_risk_reward must be finite and non-negative")

    entry_side = "buy" if proposal.side == "long" else "sell"
    exit_side = "sell" if proposal.side == "long" else "buy"
    entry_zone = tuple(
        sorted(quantize_price(price, spec, entry_side) for price in proposal.entry_zone)
    )
    stop = quantize_price(proposal.invalidation_level, spec, exit_side)
    target = quantize_price(proposal.target_level, spec, exit_side)
    entry_reference = sum(entry_zone) / 2
    risk = (
        entry_reference - stop
        if proposal.side == "long"
        else stop - entry_reference
    )
    reward = (
        target - entry_reference
        if proposal.side == "long"
        else entry_reference - target
    )
    if proposal.side == "long":
        valid_bounds = stop < entry_zone[0] and target > entry_zone[1]
    else:
        valid_bounds = stop > entry_zone[1] and target < entry_zone[0]
    if risk <= 0 or reward <= 0 or not valid_bounds:
        raise ValueError("tick_quantization_invalidates_trade_geometry")
    risk_reward = reward / risk
    if risk_reward < minimum_risk_reward:
        raise ValueError("quantized_risk_reward_below_minimum")
    return replace(
        proposal,
        entry_zone=entry_zone,
        invalidation_level=stop,
        target_level=target,
        risk_reward_ratio=risk_reward,
    )


def calibrate_horizon_risk_unit(
    bars: pd.DataFrame,
    *,
    side: Side,
    entry_price: float,
    structural_stop: float,
    pred_len: int,
    instrument_spec: InstrumentSpec | None = None,
) -> tuple[float, float]:
    """Scale stop risk by horizon volatility, capped by local structure."""
    if isinstance(pred_len, bool) or not isinstance(pred_len, int) or pred_len < 1:
        raise ValueError("pred_len must be a positive integer")
    if side not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'")
    if (
        not math.isfinite(entry_price)
        or not math.isfinite(structural_stop)
        or entry_price <= 0
        or structural_stop <= 0
    ):
        raise ValueError("entry_price and structural_stop must be finite and positive")
    close = _validated_bars(bars)["close"].to_numpy(dtype=float)
    log_returns = np.diff(np.log(close))
    sigma_bar = (
        float(np.std(log_returns, ddof=1))
        if log_returns.size > 1
        else 0.0
    )
    if not math.isfinite(sigma_bar):
        raise ValueError("Filtered bar volatility must be finite")
    structural_risk = (
        entry_price - structural_stop
        if side == "long"
        else structural_stop - entry_price
    )
    if structural_risk <= 0:
        raise ValueError("Structural stop must be beyond entry in the loss direction")
    horizon_risk = entry_price * sigma_bar * math.sqrt(pred_len)
    if instrument_spec is None:
        if horizon_risk <= 0:
            return structural_stop, structural_risk
        risk_unit = min(horizon_risk, structural_risk)
        stop = entry_price - risk_unit if side == "long" else entry_price + risk_unit
        return stop, risk_unit

    if not isinstance(instrument_spec, InstrumentSpec):
        raise TypeError("instrument_spec must be an InstrumentSpec")
    tick = float(instrument_spec.tick_size)
    risk_unit = min(max(horizon_risk, tick), structural_risk)
    exit_side = "sell" if side == "long" else "buy"
    structure_rounding_side = "sell" if side == "long" else "buy"
    raw_stop = (
        entry_price - risk_unit
        if side == "long"
        else entry_price + risk_unit
    )
    quantized_stop = quantize_price(raw_stop, instrument_spec, exit_side)
    structure_bound = quantize_price(
        structural_stop,
        instrument_spec,
        structure_rounding_side,
    )
    stop = (
        max(quantized_stop, structure_bound)
        if side == "long"
        else min(quantized_stop, structure_bound)
    )
    risk_unit = (
        entry_price - stop
        if side == "long"
        else stop - entry_price
    )
    if risk_unit <= 0 or risk_unit > structural_risk + tick * 1e-9:
        raise ValueError("Tick quantization cannot preserve structural risk bounds")
    return stop, risk_unit


def _validated_bars(bars: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(bars, pd.DataFrame) or bars.empty:
        raise ValueError("bars must be a non-empty pandas DataFrame")
    missing = set(REQUIRED_OHLC).difference(bars.columns)
    if missing:
        raise ValueError(f"bars are missing OHLC columns: {sorted(missing)}")
    frame = bars.loc[:, REQUIRED_OHLC].apply(pd.to_numeric, errors="raise").copy()
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("OHLC bars must contain only finite numbers")
    if (frame.loc[:, ["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (frame["high"] < frame[["open", "close"]].max(axis=1)).any():
        raise ValueError("Each high must be >= open and close")
    if (frame["low"] > frame[["open", "close"]].min(axis=1)).any():
        raise ValueError("Each low must be <= open and close")
    return frame


def detect_swing_points(
    bars: pd.DataFrame,
    *,
    left_bars: int = 2,
    right_bars: int = 2,
) -> list[SwingPoint]:
    """Detect strict local highs and lows with deterministic pivot windows."""
    if left_bars < 1 or right_bars < 1:
        raise ValueError("left_bars and right_bars must be positive")
    frame = _validated_bars(bars)
    points = []
    for index in range(left_bars, len(frame) - right_bars):
        window = frame.iloc[index - left_bars : index + right_bars + 1]
        high = float(frame["high"].iloc[index])
        low = float(frame["low"].iloc[index])
        other_highs = np.delete(window["high"].to_numpy(dtype=float), left_bars)
        other_lows = np.delete(window["low"].to_numpy(dtype=float), left_bars)
        timestamp = frame.index[index]
        if high > other_highs.max():
            points.append(SwingPoint(index, timestamp, high, "high"))
        if low < other_lows.min():
            points.append(SwingPoint(index, timestamp, low, "low"))
    return points


def detect_order_blocks(
    bars: pd.DataFrame,
    *,
    lookback: int = 20,
    body_multiplier: float = 1.5,
) -> list[OrderBlock]:
    """Find opposite-color candles immediately before a range-breaking impulse.

    The detector requires both an impulse body larger than recent median bodies
    and a close beyond the prior lookback range; this keeps the rule explicit
    and reproducible rather than relying on visual chart interpretation.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    if not math.isfinite(body_multiplier) or body_multiplier <= 0:
        raise ValueError("body_multiplier must be positive")
    frame = _validated_bars(bars)
    bodies = (frame["close"] - frame["open"]).abs().to_numpy(dtype=float)
    blocks = []
    for impulse_index in range(lookback, len(frame)):
        prior = frame.iloc[impulse_index - lookback : impulse_index]
        median_body = float(np.median(bodies[impulse_index - lookback : impulse_index]))
        if median_body <= 0 or bodies[impulse_index] < body_multiplier * median_body:
            continue
        impulse = frame.iloc[impulse_index]
        prior_candle = frame.iloc[impulse_index - 1]
        prior_high = float(prior["high"].max())
        prior_low = float(prior["low"].min())
        side: Side | None = None
        if impulse["close"] > impulse["open"] and impulse["close"] > prior_high:
            if prior_candle["close"] < prior_candle["open"]:
                side = "long"
        elif impulse["close"] < impulse["open"] and impulse["close"] < prior_low:
            if prior_candle["close"] > prior_candle["open"]:
                side = "short"
        if side is None:
            continue
        block_low = float(prior_candle["low"])
        block_high = float(prior_candle["high"])
        invalidation = block_low if side == "long" else block_high
        blocks.append(
            OrderBlock(
                side=side,
                index=impulse_index - 1,
                timestamp=frame.index[impulse_index - 1],
                low=block_low,
                high=block_high,
                invalidation_level=invalidation,
            )
        )
    return blocks


def detect_liquidity_sweeps(
    bars: pd.DataFrame,
    *,
    left_bars: int = 2,
    right_bars: int = 2,
) -> list[LiquiditySweep]:
    """Detect wick breaches of a confirmed swing level that close back inside."""
    frame = _validated_bars(bars)
    swings = detect_swing_points(
        frame,
        left_bars=left_bars,
        right_bars=right_bars,
    )
    sweeps = []
    for point in swings:
        for index in range(point.index + right_bars + 1, len(frame)):
            row = frame.iloc[index]
            if point.kind == "high":
                if row["high"] > point.price and row["close"] < point.price:
                    sweeps.append(
                        LiquiditySweep(
                            "short",
                            index,
                            frame.index[index],
                            point.price,
                            float(row["high"]),
                        )
                    )
            elif row["low"] < point.price and row["close"] > point.price:
                sweeps.append(
                    LiquiditySweep(
                        "long",
                        index,
                        frame.index[index],
                        point.price,
                        float(row["low"]),
                    )
                )
    return sorted(sweeps, key=lambda sweep: (sweep.index, sweep.side))


def detect_fair_value_gaps(bars: pd.DataFrame) -> list[FairValueGap]:
    """Detect three-candle bullish/bearish imbalances."""
    frame = _validated_bars(bars)
    gaps = []
    for index in range(2, len(frame)):
        earlier = frame.iloc[index - 2]
        current = frame.iloc[index]
        if current["low"] > earlier["high"]:
            gaps.append(
                FairValueGap(
                    "long",
                    index,
                    frame.index[index],
                    float(earlier["high"]),
                    float(current["low"]),
                )
            )
        elif current["high"] < earlier["low"]:
            gaps.append(
                FairValueGap(
                    "short",
                    index,
                    frame.index[index],
                    float(current["high"]),
                    float(earlier["low"]),
                )
            )
    return gaps


def find_market_structure_setup(
    bars: pd.DataFrame,
    *,
    left_bars: int = 2,
    right_bars: int = 2,
    order_block_lookback: int = 20,
    body_multiplier: float = 1.5,
    minimum_risk_reward: float = 1.5,
) -> MarketStructureSetup | None:
    """Combine a same-side sweep plus OB/FVG, or OB plus FVG, into a setup."""
    if not math.isfinite(minimum_risk_reward) or minimum_risk_reward <= 0:
        raise ValueError("minimum_risk_reward must be positive")
    frame = _validated_bars(bars)
    if len(frame) < 3:
        return None

    swings = detect_swing_points(
        frame,
        left_bars=left_bars,
        right_bars=right_bars,
    )
    sweeps = detect_liquidity_sweeps(
        frame,
        left_bars=left_bars,
        right_bars=right_bars,
    )
    blocks = detect_order_blocks(
        frame,
        lookback=order_block_lookback,
        body_multiplier=body_multiplier,
    )
    gaps = detect_fair_value_gaps(frame)
    latest_index = len(frame) - 1

    candidates: list[tuple[int, Side, OrderBlock | None, FairValueGap | None, LiquiditySweep | None]] = []
    for sweep in sweeps:
        if latest_index - sweep.index > max(3, right_bars + 1):
            continue
        same_side_blocks = [
            block for block in blocks if block.side == sweep.side and block.index <= sweep.index
        ]
        same_side_gaps = [
            gap for gap in gaps if gap.side == sweep.side and gap.index <= sweep.index
        ]
        block = same_side_blocks[-1] if same_side_blocks else None
        gap = same_side_gaps[-1] if same_side_gaps else None
        if block is not None or gap is not None:
            candidates.append((sweep.index, sweep.side, block, gap, sweep))
    for block in blocks:
        if latest_index - block.index > max(3, right_bars + 1):
            continue
        matching_gaps = [
            gap for gap in gaps if gap.side == block.side and gap.index >= block.index
        ]
        if matching_gaps:
            candidates.append(
                (max(block.index, matching_gaps[-1].index), block.side, block, matching_gaps[-1], None)
            )
    if not candidates:
        return None

    _, side, block, gap, sweep = max(candidates, key=lambda item: item[0])
    zones = []
    if block is not None:
        zones.append((block.low, block.high))
    if gap is not None:
        zones.append((gap.low, gap.high))
    if not zones:
        return None
    intersection_low = max(zone[0] for zone in zones)
    intersection_high = min(zone[1] for zone in zones)
    entry_zone = (
        (intersection_low, intersection_high)
        if intersection_low <= intersection_high
        else zones[0]
    )
    invalidation_candidates = []
    if block is not None:
        invalidation_candidates.append(block.invalidation_level)
    if sweep is not None:
        invalidation_candidates.append(sweep.wick_extreme)
    if side == "long":
        invalidation = min(invalidation_candidates or [entry_zone[0]])
    else:
        invalidation = max(invalidation_candidates or [entry_zone[1]])

    entry_reference = sum(entry_zone) / 2
    risk = (
        entry_reference - invalidation
        if side == "long"
        else invalidation - entry_reference
    )
    if risk <= 0:
        return None

    opposing_kind = "high" if side == "long" else "low"
    opposing_swings = [
        point.price
        for point in swings
        if point.kind == opposing_kind
        and (point.price > entry_reference if side == "long" else point.price < entry_reference)
    ]
    structural_target = (
        min(opposing_swings)
        if side == "long" and opposing_swings
        else max(opposing_swings)
        if side == "short" and opposing_swings
        else None
    )
    minimum_target = (
        entry_reference + minimum_risk_reward * risk
        if side == "long"
        else entry_reference - minimum_risk_reward * risk
    )
    target = (
        max(structural_target, minimum_target)
        if side == "long" and structural_target is not None
        else min(structural_target, minimum_target)
        if side == "short" and structural_target is not None
        else minimum_target
    )
    evidence = tuple(
        name
        for name, present in (
            ("liquidity_sweep", sweep is not None),
            ("order_block", block is not None),
            ("fair_value_gap", gap is not None),
        )
        if present
    )
    return MarketStructureSetup(
        side=side,
        entry_zone=(float(entry_zone[0]), float(entry_zone[1])),
        invalidation_level=float(invalidation),
        target_level=float(target),
        evidence=evidence,
    )


def _forecast_edge(forecast: dict[str, Any]) -> tuple[Side | None, float, float]:
    try:
        entry = float(forecast["entry_price"])
        summary = forecast["summary"]
        expected_close = float(summary["path_summary"]["terminal_close_mean"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "forecast requires entry_price and summary.path_summary.terminal_close_mean"
        ) from error
    if not math.isfinite(entry) or entry <= 0 or not math.isfinite(expected_close):
        raise ValueError("Forecast entry and expected close must be finite; entry positive")
    edge = expected_close - entry
    if edge == 0:
        return None, 0.0, entry
    return ("long" if edge > 0 else "short"), abs(edge), entry


def evaluate_trade_setup(
    forecast: dict[str, Any],
    macro: MacroAssessment,
    bars: pd.DataFrame,
    *,
    spread: float,
    commission: float,
    slippage: float,
    market_spread_normal: bool,
    max_spread: float,
    minimum_risk_reward: float = 1.5,
    structure_options: dict[str, Any] | None = None,
    alpha_uncertainty_multiplier: float = 1.0,
    minimum_efficiency_ratio: float = 0.1,
    market_impact: float | None = None,
    instrument_spec: InstrumentSpec | None = None,
    pred_len: int = 1,
    volatility_target: float = 0.01,
    volatility_min_multiplier: float = 0.5,
    volatility_max_multiplier: float = 1.25,
    taker_fee_bps: float = 0.0,
    maker_fee_bps: float = 0.0,
    funding_drag_bps_per_8h: float = 0.0,
    timeframe: str = "1d",
) -> TriggerDecision:
    """Apply regime, net-edge, structure, macro, and spread gates."""
    impact = 0.0 if market_impact is None else market_impact
    costs = {
        "spread": spread,
        "commission": commission,
        "slippage": slippage,
        "market_impact": impact,
    }
    for name, value in costs.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if (
        not math.isfinite(alpha_uncertainty_multiplier)
        or alpha_uncertainty_multiplier < 0
    ):
        raise ValueError("alpha_uncertainty_multiplier must be finite and non-negative")
    if (
        not math.isfinite(minimum_efficiency_ratio)
        or not 0 <= minimum_efficiency_ratio <= 1
    ):
        raise ValueError("minimum_efficiency_ratio must be in [0, 1]")
    if not math.isfinite(max_spread) or max_spread < 0:
        raise ValueError("max_spread must be finite and non-negative")
    if not isinstance(market_spread_normal, bool):
        raise ValueError("market_spread_normal must be a boolean")
    if not isinstance(macro, MacroAssessment):
        raise TypeError("macro must be a MacroAssessment")
    if isinstance(pred_len, bool) or not isinstance(pred_len, int) or pred_len < 1:
        raise ValueError("pred_len must be a positive integer")
    timeframe_hours = {
        "1m": 1 / 60,
        "5m": 5 / 60,
        "15m": 15 / 60,
        "30m": 30 / 60,
        "1h": 1.0,
        "4h": 4.0,
        "1d": 24.0,
    }.get(timeframe)
    if timeframe_hours is None:
        raise ValueError("timeframe must be a supported replay timeframe")
    if not math.isfinite(volatility_target) or volatility_target <= 0:
        raise ValueError("volatility_target must be finite and positive")
    for fee_name, fee_value in (
        ("taker_fee_bps", taker_fee_bps),
        ("maker_fee_bps", maker_fee_bps),
        ("funding_drag_bps_per_8h", funding_drag_bps_per_8h),
    ):
        if not math.isfinite(fee_value) or fee_value < 0:
            raise ValueError(f"{fee_name} must be finite and non-negative")
    if (
        not math.isfinite(volatility_min_multiplier)
        or not math.isfinite(volatility_max_multiplier)
        or not 0 < volatility_min_multiplier <= volatility_max_multiplier
    ):
        raise ValueError("volatility multiplier bounds must be finite and ordered")
    forecast_health = forecast.get("health", {})
    calibration_state = (
        str(forecast_health.get("state", "GREEN"))
        if isinstance(forecast_health, dict)
        else "GREEN"
    )
    if calibration_state not in {"GREEN", "AMBER", "RED"}:
        raise ValueError("forecast health state must be GREEN, AMBER, or RED")
    calibration_multiplier = {
        "GREEN": 1.0,
        "AMBER": 0.5,
        "RED": 0.0,
    }[calibration_state]

    side, edge, entry = _forecast_edge(forecast)
    try:
        summary = forecast["summary"]
        path_summary = summary["path_summary"]
        terminal_return_std = float(path_summary["terminal_return_std"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "forecast requires summary.path_summary.terminal_return_std"
        ) from error
    if not math.isfinite(terminal_return_std) or terminal_return_std < 0:
        raise ValueError("Forecast terminal_return_std must be finite and non-negative")
    forecast_std = terminal_return_std * entry
    sigma_alpha = forecast_std
    forecast_confidence = forecast.get("summary", {}).get("confidence_score", 0.0)
    try:
        forecast_confidence = float(forecast_confidence)
    except (TypeError, ValueError) as error:
        raise ValueError("Forecast confidence must be numeric") from error
    if not math.isfinite(forecast_confidence) or not 0 <= forecast_confidence <= 1:
        raise ValueError("Forecast confidence must be in [0, 1]")
    combined_confidence = forecast_confidence * macro.confidence

    setup = find_market_structure_setup(
        bars,
        minimum_risk_reward=minimum_risk_reward,
        **(structure_options or {}),
    )
    close_prices = _validated_bars(bars)["close"].to_numpy(dtype=float)
    log_returns = np.diff(np.log(close_prices))
    realized_volatility = (
        float(np.std(log_returns, ddof=1)) if log_returns.size > 1 else 0.0
    )
    volatility_multiplier = (
        float(np.clip(
            volatility_target / realized_volatility,
            volatility_min_multiplier,
            volatility_max_multiplier,
        ))
        if realized_volatility > 0
        else 1.0
    )
    path_metrics: dict[str, Any] | None = None
    if (
        side is not None
        and setup is not None
        and setup.side == side
        and forecast.get("paths")
    ):
        horizon_hours = timeframe_hours * pred_len
        funding_settlements = ceil(horizon_hours / 8)
        futures_fee_cost = (
            entry * (taker_fee_bps + maker_fee_bps) / 10_000
        )
        funding_cost = (
            entry
            * funding_drag_bps_per_8h
            / 10_000
            * funding_settlements
        )
        path_metrics = path_trade_metrics(
            forecast["paths"],
            entry_price=sum(setup.entry_zone) / 2,
            side=side,
            stop_price=setup.invalidation_level,
            target_price=setup.target_level,
            round_trip_cost=(
                spread
                + slippage
                + impact
                + 2 * commission
                + futures_fee_cost
                + funding_cost
            ),
        )
    permutation_entropy = (
        macro.permutation_entropy
        if macro.permutation_entropy is not None
        else calculate_permutation_entropy(np.diff(np.log(close_prices)))
    )
    if not math.isfinite(permutation_entropy) or not 0 <= permutation_entropy <= 1:
        raise ValueError("macro permutation_entropy must be in [0, 1]")
    efficiency_ratio = calculate_kaufman_efficiency_ratio(bars["close"])
    if macro.permutation_entropy is None:
        regime_multiplier = calculate_regime_permission_multiplier(bars["close"])
        regime_label = (
            "STRESSED"
            if regime_multiplier == 0
            else "CALM"
            if regime_multiplier >= 0.75
            else "ELEVATED"
        )
    else:
        regime_multiplier = macro.regime_permission_multiplier
        regime_label = macro.regime_label
    if not math.isfinite(regime_multiplier) or not 0 <= regime_multiplier <= 1:
        raise ValueError("regime_permission_multiplier must be in [0, 1]")
    if regime_label not in {"CALM", "ELEVATED", "STRESSED"}:
        raise ValueError("regime_label must be CALM, ELEVATED, or STRESSED")
    net_alpha = edge * regime_multiplier
    estimated_slippage = slippage + impact
    horizon_hours = timeframe_hours * pred_len
    funding_settlements = ceil(horizon_hours / 8)
    futures_fee_cost = entry * (taker_fee_bps + maker_fee_bps) / 10_000
    funding_cost = (
        entry
        * funding_drag_bps_per_8h
        / 10_000
        * funding_settlements
    )
    round_trip_fees = 2 * commission + futures_fee_cost + funding_cost
    round_trip_cost = spread + estimated_slippage + round_trip_fees
    edge_threshold = (
        spread
        + estimated_slippage
        + round_trip_fees
        + alpha_uncertainty_multiplier * forecast_std
    )
    reasons = []
    if permutation_entropy > ENTROPY_BLOCK_THRESHOLD:
        reasons.append("regime_blocked_high_entropy")
    if regime_label == "STRESSED" or regime_multiplier <= 0:
        reasons.append("regime_stressed_halt")
    if efficiency_ratio < minimum_efficiency_ratio:
        reasons.append("low_market_efficiency")
    if net_alpha <= edge_threshold:
        reasons.append("net_edge_below_cost_hurdle")
    if calibration_state == "RED":
        reasons.append("forecaster_health_red")
    if setup is None or setup.side != side:
        reasons.append("no_valid_same_direction_market_structure_setup")
    if path_metrics is not None and float(path_metrics["ev_net_fraction"]) <= 0:
        reasons.append("path_expected_value_not_positive")
    if macro.blackout_active:
        reasons.append("macro_blackout_active")
    if not market_spread_normal or spread > max_spread:
        reasons.append("market_spread_abnormal")
    if reasons or setup is None or side is None:
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=tuple(reasons or ["no_directional_kronos_edge"]),
            kronos_edge=edge,
            round_trip_cost=round_trip_cost,
            macro_adjusted_confidence=combined_confidence,
            normalized_entropy=permutation_entropy,
            efficiency_ratio=efficiency_ratio,
            regime_multiplier=regime_multiplier,
            sigma_alpha=sigma_alpha,
            net_alpha=net_alpha,
            net_edge_threshold=edge_threshold,
            permutation_entropy=permutation_entropy,
            regime_label=regime_label,
            p_T=(float(path_metrics["p_T"]) if path_metrics else None),
            p_S=(float(path_metrics["p_S"]) if path_metrics else None),
            p_H=(float(path_metrics["p_H"]) if path_metrics else None),
            ev_net_fraction=(
                float(path_metrics["ev_net_fraction"]) if path_metrics else None
            ),
            se_mc=float(path_metrics["SE_mc"]) if path_metrics else None,
            p_T_wilson_lower_95=(
                float(path_metrics["p_T_wilson_lower_95"]) if path_metrics else None
            ),
            volatility_multiplier=volatility_multiplier,
            calibration_state=calibration_state,
            calibration_multiplier=calibration_multiplier,
        )

    entry_zone = setup.entry_zone
    if instrument_spec is not None:
        entry_side = "buy" if side == "long" else "sell"
        entry_zone = tuple(
            sorted(
                quantize_price(price, instrument_spec, entry_side)
                for price in entry_zone
            )
        )
        sizing_entry = quantize_price(
            sum(entry_zone) / 2,
            instrument_spec,
            side,
        )
    else:
        sizing_entry = sum(entry_zone) / 2
    risk = (
        sizing_entry - setup.invalidation_level
        if side == "long"
        else setup.invalidation_level - sizing_entry
    )
    reward = (
        setup.target_level - sizing_entry
        if side == "long"
        else sizing_entry - setup.target_level
    )
    if risk <= 0 or reward <= 0:
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=("invalid_structure_risk_or_target_geometry",),
            kronos_edge=edge,
            round_trip_cost=round_trip_cost,
            macro_adjusted_confidence=combined_confidence,
            normalized_entropy=permutation_entropy,
            efficiency_ratio=efficiency_ratio,
            regime_multiplier=regime_multiplier,
            sigma_alpha=sigma_alpha,
            net_alpha=net_alpha,
            net_edge_threshold=edge_threshold,
            permutation_entropy=permutation_entropy,
            regime_label=regime_label,
            volatility_multiplier=volatility_multiplier,
            calibration_state=calibration_state,
            calibration_multiplier=calibration_multiplier,
        )
    if reward / risk < minimum_risk_reward:
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=("risk_reward_below_minimum",),
            kronos_edge=edge,
            round_trip_cost=round_trip_cost,
            macro_adjusted_confidence=combined_confidence,
            normalized_entropy=permutation_entropy,
            efficiency_ratio=efficiency_ratio,
            regime_multiplier=regime_multiplier,
            sigma_alpha=sigma_alpha,
            net_alpha=net_alpha,
            net_edge_threshold=edge_threshold,
            permutation_entropy=permutation_entropy,
            regime_label=regime_label,
            volatility_multiplier=volatility_multiplier,
            calibration_state=calibration_state,
            calibration_multiplier=calibration_multiplier,
        )

    try:
        calibrated_stop, risk_unit = calibrate_horizon_risk_unit(
            bars,
            side=side,
            entry_price=sizing_entry,
            structural_stop=setup.invalidation_level,
            pred_len=pred_len,
            instrument_spec=instrument_spec,
        )
    except ValueError as error:
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=(f"horizon_risk_calibration_failed:{error}",),
            kronos_edge=edge,
            round_trip_cost=round_trip_cost,
            macro_adjusted_confidence=combined_confidence,
            normalized_entropy=permutation_entropy,
            efficiency_ratio=efficiency_ratio,
            regime_multiplier=regime_multiplier,
            sigma_alpha=sigma_alpha,
            net_alpha=net_alpha,
            net_edge_threshold=edge_threshold,
            permutation_entropy=permutation_entropy,
            regime_label=regime_label,
            volatility_multiplier=volatility_multiplier,
            calibration_state=calibration_state,
            calibration_multiplier=calibration_multiplier,
        )
    proposal = TradeProposal(
        side=side,
        entry_zone=entry_zone,
        invalidation_level=calibrated_stop,
        target_level=setup.target_level,
        risk_reward_ratio=reward / risk_unit,
    )
    if instrument_spec is not None:
        try:
            proposal = quantize_trade_proposal(
                proposal,
                instrument_spec,
                minimum_risk_reward=minimum_risk_reward,
            )
        except ValueError as error:
            return TriggerDecision(
                approved=False,
                proposal=None,
                rejection_reasons=(str(error),),
                kronos_edge=edge,
                round_trip_cost=round_trip_cost,
                macro_adjusted_confidence=combined_confidence,
                normalized_entropy=permutation_entropy,
                efficiency_ratio=efficiency_ratio,
                regime_multiplier=regime_multiplier,
                sigma_alpha=sigma_alpha,
                net_alpha=net_alpha,
                net_edge_threshold=edge_threshold,
                permutation_entropy=permutation_entropy,
                regime_label=regime_label,
                volatility_multiplier=volatility_multiplier,
                calibration_state=calibration_state,
                calibration_multiplier=calibration_multiplier,
            )
        risk_unit = (
            sizing_entry - proposal.invalidation_level
            if side == "long"
            else proposal.invalidation_level - sizing_entry
        )
    return TriggerDecision(
        approved=True,
        proposal=proposal,
        rejection_reasons=(),
        kronos_edge=edge,
        round_trip_cost=round_trip_cost,
        macro_adjusted_confidence=combined_confidence,
        normalized_entropy=permutation_entropy,
        efficiency_ratio=efficiency_ratio,
        regime_multiplier=regime_multiplier,
        sigma_alpha=sigma_alpha,
        net_alpha=net_alpha,
        net_edge_threshold=edge_threshold,
        permutation_entropy=permutation_entropy,
        regime_label=regime_label,
        risk_unit=risk_unit,
        p_T=(float(path_metrics["p_T"]) if path_metrics else None),
        p_S=(float(path_metrics["p_S"]) if path_metrics else None),
        p_H=(float(path_metrics["p_H"]) if path_metrics else None),
        ev_net_fraction=(
            float(path_metrics["ev_net_fraction"]) if path_metrics else None
        ),
        se_mc=float(path_metrics["SE_mc"]) if path_metrics else None,
        p_T_wilson_lower_95=(
            float(path_metrics["p_T_wilson_lower_95"]) if path_metrics else None
        ),
        volatility_multiplier=volatility_multiplier,
        calibration_state=calibration_state,
        calibration_multiplier=calibration_multiplier,
    )


__all__ = [
    "FairValueGap",
    "LiquiditySweep",
    "MarketStructureSetup",
    "OrderBlock",
    "SwingPoint",
    "TradeProposal",
    "TriggerDecision",
    "calibrate_horizon_risk_unit",
    "detect_fair_value_gaps",
    "detect_liquidity_sweeps",
    "detect_order_blocks",
    "detect_swing_points",
    "evaluate_trade_setup",
    "find_market_structure_setup",
    "quantize_trade_proposal",
]
