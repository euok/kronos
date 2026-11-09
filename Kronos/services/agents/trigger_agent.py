"""Deterministic market-structure detection and trade-trigger gating."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .macro_agent import MacroAssessment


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
        invalidation = entry_zone[0] if side == "long" else entry_zone[1]
        risk = abs(entry_reference - invalidation)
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
) -> TriggerDecision:
    """Apply cost, structure, macro-blackout, and spread gates to a forecast."""
    costs = {"spread": spread, "commission": commission, "slippage": slippage}
    for name, value in costs.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not math.isfinite(max_spread) or max_spread < 0:
        raise ValueError("max_spread must be finite and non-negative")
    if not isinstance(market_spread_normal, bool):
        raise ValueError("market_spread_normal must be a boolean")
    if not isinstance(macro, MacroAssessment):
        raise TypeError("macro must be a MacroAssessment")

    side, edge, entry = _forecast_edge(forecast)
    round_trip_cost = spread + commission + slippage
    edge_threshold = 2 * round_trip_cost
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
    reasons = []
    if edge <= edge_threshold or math.isclose(
        edge, edge_threshold, rel_tol=1e-12, abs_tol=1e-12
    ):
        reasons.append("kronos_edge_not_above_two_times_round_trip_cost")
    if setup is None or setup.side != side:
        reasons.append("no_valid_same_direction_market_structure_setup")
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
        )

    entry_zone = setup.entry_zone
    entry_reference = min(max(entry, entry_zone[0]), entry_zone[1])
    risk = (
        entry_reference - setup.invalidation_level
        if side == "long"
        else setup.invalidation_level - entry_reference
    )
    reward = (
        setup.target_level - entry_reference
        if side == "long"
        else entry_reference - setup.target_level
    )
    if risk <= 0 or reward <= 0:
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=("invalid_structure_risk_or_target_geometry",),
            kronos_edge=edge,
            round_trip_cost=round_trip_cost,
            macro_adjusted_confidence=combined_confidence,
        )
    risk_reward = reward / risk
    if risk_reward < minimum_risk_reward:
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=("risk_reward_below_minimum",),
            kronos_edge=edge,
            round_trip_cost=round_trip_cost,
            macro_adjusted_confidence=combined_confidence,
        )

    proposal = TradeProposal(
        side=side,
        entry_zone=entry_zone,
        invalidation_level=setup.invalidation_level,
        target_level=setup.target_level,
        risk_reward_ratio=float(risk_reward),
    )
    return TriggerDecision(
        approved=True,
        proposal=proposal,
        rejection_reasons=(),
        kronos_edge=edge,
        round_trip_cost=round_trip_cost,
        macro_adjusted_confidence=combined_confidence,
    )


__all__ = [
    "FairValueGap",
    "LiquiditySweep",
    "MarketStructureSetup",
    "OrderBlock",
    "SwingPoint",
    "TradeProposal",
    "TriggerDecision",
    "detect_fair_value_gaps",
    "detect_liquidity_sweeps",
    "detect_order_blocks",
    "detect_swing_points",
    "evaluate_trade_setup",
    "find_market_structure_setup",
]
