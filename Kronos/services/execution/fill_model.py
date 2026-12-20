"""Deterministic replay fill model for entries and exits."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal
from collections.abc import Mapping


def _ohlc_value(bar: object, name: str) -> float:
    if isinstance(bar, Mapping):
        return float(bar[name])
    value = getattr(bar, name, None)
    if value is not None:
        return float(value)
    try:
        return float(bar[name])  # type: ignore[index]
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"bar is missing {name}") from error


@dataclass(frozen=True)
class FillModel:
    spread_multiplier: float = 1.0
    stop_tick_stress: int = 0
    slippage_ticks: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.spread_multiplier) or self.spread_multiplier < 1.0:
            raise ValueError("spread_multiplier must be finite and at least 1.0")
        if isinstance(self.stop_tick_stress, bool) or not isinstance(self.stop_tick_stress, int):
            raise ValueError("stop_tick_stress must be an integer")
        if self.stop_tick_stress not in {0, 1, 2}:
            raise ValueError("stop_tick_stress must be 0, 1, or 2")
        if not math.isfinite(self.slippage_ticks) or self.slippage_ticks < 0:
            raise ValueError("slippage_ticks must be finite and non-negative")

    def entry_fill(
        self,
        approval: object,
        bar: object,
        tick_size: float,
        *,
        side: Literal["buy", "sell"] | None = None,
    ) -> float | None:
        """Fill an approval only if the entry limit is trade-through by 1 tick."""
        entry = float(getattr(approval, "entry_price"))
        collar_min = float(getattr(approval, "collar_min_price"))
        collar_max = float(getattr(approval, "collar_max_price"))
        fill_side = side or str(getattr(approval, "side"))
        low = _ohlc_value(bar, "low")
        high = _ohlc_value(bar, "high")
        if fill_side in {"buy", "long"}:
            if entry < collar_min or entry > collar_max:
                return None
            if high < entry:
                return None
            fill = entry
        else:
            if entry < collar_min or entry > collar_max:
                return None
            if low > entry:
                return None
            fill = entry
        return fill

    def stop_exit_price(
        self,
        stop_price: float,
        side: Literal["buy", "sell"],
        *,
        bar_low: float,
        bar_high: float,
        tick_size: float,
    ) -> float:
        """Stops gap through without collar clamping."""
        stress = self.stop_tick_stress * tick_size
        if side == "sell":
            gap_price = stop_price - stress
            if bar_low < gap_price:
                return gap_price
            return stop_price
        gap_price = stop_price + stress
        if bar_high > gap_price:
            return gap_price
        return stop_price

    def limit_exit_price(
        self,
        limit_price: float,
        side: Literal["buy", "sell"],
        *,
        bar_low: float,
        bar_high: float,
        tick_size: float,
    ) -> float | None:
        """Partial/target limit fills require trade-through by at least one tick."""
        if side == "sell":
            if bar_high >= limit_price + tick_size:
                return limit_price
            return None
        if bar_low <= limit_price - tick_size:
            return limit_price
        return None

    def exit_price(
        self,
        price: float,
        side: Literal["buy", "sell"],
        *,
        bar: object,
        tick_size: float,
        reason: str,
        spread: float = 0.0,
        slippage: float = 0.0,
    ) -> float | None:
        low = _ohlc_value(bar, "low")
        high = _ohlc_value(bar, "high")
        close = _ohlc_value(bar, "close")
        stressed_spread = spread * self.spread_multiplier
        adjustment = stressed_spread * 0.5 + slippage
        if reason in {"STOP_LOSS", "TRAILING_STOP"}:
            return self.stop_exit_price(
                price,
                side,
                bar_low=low,
                bar_high=high,
                tick_size=tick_size,
            )
        if reason in {"PARTIAL_1R", "TAKE_PROFIT"}:
            filled = self.limit_exit_price(
                price,
                side,
                bar_low=low,
                bar_high=high,
                tick_size=tick_size,
            )
            if filled is None:
                return None
            return filled - adjustment if side == "sell" else filled + adjustment
        if side == "sell":
            return close - adjustment
        return close + adjustment
