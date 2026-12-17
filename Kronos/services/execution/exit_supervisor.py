"""Causal, protected exit management for replayed positions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import pandas as pd

from services.instruments import (
    InstrumentSpec,
    price_is_tick_aligned,
    quantize_price,
    quantize_quantity,
)


ExitReason = Literal[
    "STOP_LOSS",
    "PARTIAL_1R",
    "TRAILING_STOP",
    "TIME_DECAY",
    "TAKE_PROFIT",
]


@dataclass(frozen=True)
class ExitOrder:
    reason: ExitReason
    side: Literal["buy", "sell"]
    units: float
    limit_price: float
    collar_low: float
    collar_high: float
    order_type: Literal["LIMIT"] = "LIMIT"
    is_final: bool = False


@dataclass
class ManagedPosition:
    side: Literal["long", "short"]
    entry_price: float
    initial_units: float
    remaining_units: float
    stop_price: float
    target_price: float
    risk_unit: float
    instrument_spec: InstrumentSpec
    bars_held: int = 0
    partial_taken: bool = False
    trailing_stop_active: bool = False
    closed: bool = False


class ExitSupervisor:
    """Apply partial, trailing, and time exits with bounded limit orders."""

    def __init__(
        self,
        *,
        max_hold_bars: int,
        max_slippage: float = 0.0,
        partial_fraction: float = 0.5,
        partial_profit_r: float = 1.0,
        trailing_start_r: float = 1.5,
        trailing_atr_multiple: float = 1.5,
        structure_lookback: int = 5,
    ) -> None:
        if isinstance(max_hold_bars, bool) or not isinstance(max_hold_bars, int) or max_hold_bars < 1:
            raise ValueError("max_hold_bars must be a positive integer")
        if not math.isfinite(max_slippage) or max_slippage < 0:
            raise ValueError("max_slippage must be finite and non-negative")
        if not math.isfinite(partial_fraction) or not 0 < partial_fraction < 1:
            raise ValueError("partial_fraction must be between zero and one")
        if not math.isfinite(partial_profit_r) or partial_profit_r <= 0:
            raise ValueError("partial_profit_r must be finite and positive")
        if not math.isfinite(trailing_start_r) or trailing_start_r <= 0:
            raise ValueError("trailing_start_r must be finite and positive")
        if not math.isfinite(trailing_atr_multiple) or trailing_atr_multiple <= 0:
            raise ValueError("trailing_atr_multiple must be finite and positive")
        if (
            isinstance(structure_lookback, bool)
            or not isinstance(structure_lookback, int)
            or structure_lookback < 1
        ):
            raise ValueError("structure_lookback must be a positive integer")
        self.max_hold_bars = max_hold_bars
        self.max_slippage = max_slippage
        self.partial_fraction = partial_fraction
        self.partial_profit_r = partial_profit_r
        self.trailing_start_r = trailing_start_r
        self.trailing_atr_multiple = trailing_atr_multiple
        self.structure_lookback = structure_lookback

    def open_position(
        self,
        *,
        side: str,
        entry_price: float,
        units: float,
        stop_price: float,
        target_price: float,
        instrument_spec: InstrumentSpec,
    ) -> ManagedPosition:
        if side not in ("long", "short"):
            raise ValueError("side must be 'long' or 'short'")
        if not isinstance(instrument_spec, InstrumentSpec):
            raise TypeError("instrument_spec must be an InstrumentSpec")
        if instrument_spec.settlement_mode != "T+0":
            raise ValueError("Intraday exits require a T+0 instrument")
        for name, value in (
            ("entry_price", entry_price),
            ("stop_price", stop_price),
            ("target_price", target_price),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            if not price_is_tick_aligned(value, instrument_spec):
                raise ValueError(f"{name} must conform to tick_size")
        quantized_units = quantize_quantity(units, instrument_spec)
        if not math.isclose(quantized_units, units, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("units must already conform to lot_step")
        risk_unit = (
            entry_price - stop_price
            if side == "long"
            else stop_price - entry_price
        )
        reward = (
            target_price - entry_price
            if side == "long"
            else entry_price - target_price
        )
        if risk_unit <= 0 or reward <= 0:
            raise ValueError("stop and target must be on the correct side of entry")
        return ManagedPosition(
            side=side,
            entry_price=entry_price,
            initial_units=quantized_units,
            remaining_units=quantized_units,
            stop_price=stop_price,
            target_price=target_price,
            risk_unit=risk_unit,
            instrument_spec=instrument_spec,
        )

    def on_bar(
        self,
        position: ManagedPosition,
        bar: Any,
        *,
        recent_bars: pd.DataFrame,
        fee_per_side_per_unit: float = 0.0,
    ) -> tuple[ExitOrder, ...]:
        """Update one position using only the supplied completed OHLC bar."""
        if position.closed:
            return ()
        if not math.isfinite(fee_per_side_per_unit) or fee_per_side_per_unit < 0:
            raise ValueError("fee_per_side_per_unit must be finite and non-negative")
        ohlc = self._ohlc(bar)
        if not isinstance(recent_bars, pd.DataFrame) or recent_bars.empty:
            raise ValueError("recent_bars must be a non-empty DataFrame")
        position.bars_held += 1
        is_long = position.side == "long"
        stop_hit = (
            ohlc["low"] <= position.stop_price
            if is_long
            else ohlc["high"] >= position.stop_price
        )
        if stop_hit:
            reason: ExitReason = (
                "TRAILING_STOP" if position.trailing_stop_active else "STOP_LOSS"
            )
            return (self._close_all(position, position.stop_price, reason),)

        target_hit = (
            ohlc["high"] >= position.target_price
            if is_long
            else ohlc["low"] <= position.target_price
        )
        partial_price = (
            position.entry_price + self.partial_profit_r * position.risk_unit
            if is_long
            else position.entry_price - self.partial_profit_r * position.risk_unit
        )
        partial_hit = (
            ohlc["high"] >= partial_price
            if is_long
            else ohlc["low"] <= partial_price
        )
        partial_before_target = (
            position.target_price > partial_price
            if is_long
            else position.target_price < partial_price
        )
        actions: list[ExitOrder] = []
        if (
            partial_hit
            and not position.partial_taken
            and partial_before_target
        ):
            partial = self._close_partial(
                position,
                partial_price,
                fee_per_side_per_unit,
            )
            if partial is not None:
                actions.append(partial)

        if target_hit:
            actions.append(self._close_all(position, position.target_price, "TAKE_PROFIT"))
            return tuple(actions)

        if (
            ohlc["close"] is not None
            and not position.closed
            and position.bars_held >= self.max_hold_bars
        ):
            actions.append(self._close_all(position, ohlc["close"], "TIME_DECAY"))
            return tuple(actions)

        if self._trailing_threshold_hit(position, ohlc):
            self._update_trailing_stop(position, recent_bars)
        return tuple(actions)

    def force_close(
        self,
        position: ManagedPosition,
        reference_price: float,
    ) -> ExitOrder:
        """Close a remaining position at a replay boundary with a protected order."""
        if position.closed:
            raise ValueError("Cannot force-close an already closed position")
        if not math.isfinite(reference_price) or reference_price <= 0:
            raise ValueError("reference_price must be finite and positive")
        return self._close_all(position, reference_price, "TIME_DECAY")

    def _close_partial(
        self,
        position: ManagedPosition,
        reference_price: float,
        fee_per_side_per_unit: float,
    ) -> ExitOrder | None:
        try:
            units = quantize_quantity(
                position.initial_units * self.partial_fraction,
                position.instrument_spec,
            )
            remainder = quantize_quantity(
                float(Decimal(str(position.remaining_units)) - Decimal(str(units))),
                position.instrument_spec,
            )
        except ValueError:
            return None
        if remainder <= 0:
            return None
        action = self._order(
            position,
            units,
            reference_price,
            "PARTIAL_1R",
            is_final=False,
        )
        position.remaining_units = remainder
        position.partial_taken = True
        break_even_buffer = 2 * fee_per_side_per_unit + self.max_slippage
        if position.side == "long":
            break_even = quantize_price(
                position.entry_price + break_even_buffer,
                position.instrument_spec,
                "buy",
            )
            position.stop_price = max(position.stop_price, break_even)
        else:
            break_even = quantize_price(
                max(position.instrument_spec.tick_size, position.entry_price - break_even_buffer),
                position.instrument_spec,
                "sell",
            )
            position.stop_price = min(position.stop_price, break_even)
        return action

    def _close_all(
        self,
        position: ManagedPosition,
        reference_price: float,
        reason: ExitReason,
    ) -> ExitOrder:
        action = self._order(
            position,
            position.remaining_units,
            reference_price,
            reason,
            is_final=True,
        )
        position.remaining_units = 0.0
        position.closed = True
        return action

    def _order(
        self,
        position: ManagedPosition,
        units: float,
        reference_price: float,
        reason: ExitReason,
        *,
        is_final: bool,
    ) -> ExitOrder:
        side: Literal["buy", "sell"] = (
            "sell" if position.side == "long" else "buy"
        )
        spec = position.instrument_spec
        limit_price = quantize_price(reference_price, spec, side)
        collar_low = quantize_price(
            max(float(spec.tick_size), reference_price - self.max_slippage),
            spec,
            "sell",
        )
        collar_high = quantize_price(
            reference_price + self.max_slippage,
            spec,
            "buy",
        )
        if not collar_low <= limit_price <= collar_high:
            raise RuntimeError("Quantized exit limit falls outside its price collar")
        return ExitOrder(
            reason=reason,
            side=side,
            units=units,
            limit_price=limit_price,
            collar_low=collar_low,
            collar_high=collar_high,
            is_final=is_final,
        )

    def _trailing_threshold_hit(self, position: ManagedPosition, ohlc: dict[str, float]) -> bool:
        if position.side == "long":
            return (
                ohlc["high"]
                >= position.entry_price + self.trailing_start_r * position.risk_unit
            )
        return (
            ohlc["low"]
            <= position.entry_price - self.trailing_start_r * position.risk_unit
        )

    def _update_trailing_stop(
        self,
        position: ManagedPosition,
        recent_bars: pd.DataFrame,
    ) -> None:
        frame = recent_bars.loc[:, ["high", "low", "close"]].tail(
            self.structure_lookback
        )
        values = frame.to_numpy(dtype=float)
        if values.size == 0 or not np.isfinite(values).all():
            return
        highs, lows, closes = values[:, 0], values[:, 1], values[:, 2]
        previous_closes = np.concatenate(([closes[0]], closes[:-1]))
        true_ranges = np.maximum.reduce(
            (
                highs - lows,
                np.abs(highs - previous_closes),
                np.abs(lows - previous_closes),
            )
        )
        atr = float(np.mean(true_ranges))
        latest_close = float(closes[-1])
        if position.side == "long":
            candidate = max(
                float(np.min(lows)),
                latest_close - self.trailing_atr_multiple * atr,
            )
            if candidate <= position.stop_price or candidate >= latest_close:
                return
            new_stop = quantize_price(candidate, position.instrument_spec, "buy")
            if new_stop < latest_close and new_stop > position.stop_price:
                position.stop_price = new_stop
                position.trailing_stop_active = True
        else:
            candidate = min(
                float(np.max(highs)),
                latest_close + self.trailing_atr_multiple * atr,
            )
            if candidate >= position.stop_price or candidate <= latest_close:
                return
            new_stop = quantize_price(candidate, position.instrument_spec, "sell")
            if new_stop > latest_close and new_stop < position.stop_price:
                position.stop_price = new_stop
                position.trailing_stop_active = True

    @staticmethod
    def _ohlc(bar: Any) -> dict[str, float]:
        try:
            values = {
                name: float(bar[name])
                for name in ("open", "high", "low", "close")
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("bar must provide numeric open, high, low, and close") from error
        if not all(math.isfinite(value) and value > 0 for value in values.values()):
            raise ValueError("bar OHLC values must be finite and positive")
        if values["high"] < max(values["open"], values["close"]):
            raise ValueError("bar high must be >= open and close")
        if values["low"] > min(values["open"], values["close"]):
            raise ValueError("bar low must be <= open and close")
        return values


__all__ = [
    "ExitOrder",
    "ExitReason",
    "ExitSupervisor",
    "ManagedPosition",
]
