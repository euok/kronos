"""Quantized execution slicing and basic cancel-churn surveillance."""

from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from enum import Enum
from typing import Callable

from services.instruments import (
    InstrumentSpec,
    price_is_tick_aligned,
    quantize_price,
)
from services.risk.risk_gate import RiskApproval


class EscalationStage(str, Enum):
    PASSIVE_TOUCH = "PASSIVE_TOUCH"
    MID_PEG = "MID_PEG"
    COLLARED_AGGRESSIVE = "COLLARED_AGGRESSIVE"


ESCALATION_STAGES = tuple(EscalationStage)


@dataclass(frozen=True)
class ExecutionSlice:
    parent_decision_id: str
    child_index: int
    child_count: int
    units: float
    delay_ms: int
    ladder_prices: tuple[float, float, float]
    stage: EscalationStage = EscalationStage.PASSIVE_TOUCH

    @property
    def child_decision_id(self) -> str:
        return f"{self.parent_decision_id}:slice:{self.child_index}"

    @property
    def limit_price(self) -> float:
        return self.ladder_prices[ESCALATION_STAGES.index(self.stage)]

    def advance(self) -> ExecutionSlice:
        stage_index = ESCALATION_STAGES.index(self.stage)
        if stage_index == len(ESCALATION_STAGES) - 1:
            return self
        return ExecutionSlice(
            parent_decision_id=self.parent_decision_id,
            child_index=self.child_index,
            child_count=self.child_count,
            units=self.units,
            delay_ms=self.delay_ms,
            ladder_prices=self.ladder_prices,
            stage=ESCALATION_STAGES[stage_index + 1],
        )


class ConductViolationError(RuntimeError):
    """Raised when an order cancellation would violate conduct controls."""


@dataclass
class _OrderConductState:
    submitted_at: float
    fills: int = 0
    cancels: int = 0
    cancel_reservations: int = 0


class ConductSurveillanceGuard:
    """Enforce minimum resting time and a bounded cancel-to-fill ratio."""

    def __init__(
        self,
        *,
        min_resting_lifetime_seconds: float = 1.0,
        max_cancel_to_fill_ratio: float = 3.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            not math.isfinite(min_resting_lifetime_seconds)
            or min_resting_lifetime_seconds < 0
        ):
            raise ValueError("min_resting_lifetime_seconds must be finite and non-negative")
        if (
            not math.isfinite(max_cancel_to_fill_ratio)
            or max_cancel_to_fill_ratio < 0
        ):
            raise ValueError("max_cancel_to_fill_ratio must be finite and non-negative")
        if not callable(monotonic):
            raise TypeError("monotonic must be callable")
        self.min_resting_lifetime_seconds = min_resting_lifetime_seconds
        self.max_cancel_to_fill_ratio = max_cancel_to_fill_ratio
        self._monotonic = monotonic
        self._orders: dict[str, _OrderConductState] = {}
        self._lock = threading.RLock()

    def register_order(self, order_id: str, *, submitted_at: float | None = None) -> None:
        self._validate_order_id(order_id)
        timestamp = self._monotonic() if submitted_at is None else submitted_at
        if not math.isfinite(timestamp):
            raise ValueError("submitted_at must be finite")
        with self._lock:
            self._orders.setdefault(order_id, _OrderConductState(timestamp))

    def record_fill(self, order_id: str, units: float = 1.0) -> None:
        self._validate_order_id(order_id)
        if not math.isfinite(units) or units <= 0:
            raise ValueError("fill units must be finite and positive")
        with self._lock:
            state = self._orders.get(order_id)
            if state is None:
                state = _OrderConductState(self._monotonic())
                self._orders[order_id] = state
            state.fills += 1

    def authorize_cancel(self, order_id: str, *, now: float | None = None) -> None:
        self._validate_order_id(order_id)
        timestamp = self._monotonic() if now is None else now
        if not math.isfinite(timestamp):
            raise ValueError("now must be finite")
        with self._lock:
            state = self._orders.get(order_id)
            if state is None:
                raise ConductViolationError("order has no observed resting lifetime")
            lifetime = timestamp - state.submitted_at
            if lifetime < self.min_resting_lifetime_seconds:
                raise ConductViolationError(
                    "minimum_order_resting_lifetime_not_met"
                )
            projected_ratio = (
                state.cancels + state.cancel_reservations + 1
            ) / max(state.fills, 1)
            if projected_ratio > self.max_cancel_to_fill_ratio:
                raise ConductViolationError("cancel_to_fill_ratio_exceeded")
            state.cancel_reservations += 1

    def record_cancel(self, order_id: str) -> None:
        self._validate_order_id(order_id)
        with self._lock:
            state = self._orders.get(order_id)
            if state is None:
                raise ConductViolationError("cannot record a cancel for an unknown order")
            if state.cancel_reservations:
                state.cancel_reservations -= 1
            state.cancels += 1

    def cancel_failed(self, order_id: str) -> None:
        self._validate_order_id(order_id)
        with self._lock:
            state = self._orders.get(order_id)
            if state is not None and state.cancel_reservations:
                state.cancel_reservations -= 1

    def cancel_to_fill_ratio(self, order_id: str) -> float:
        self._validate_order_id(order_id)
        with self._lock:
            state = self._orders.get(order_id)
            if state is None:
                return 0.0
            return state.cancels / max(state.fills, 1)

    @staticmethod
    def _validate_order_id(order_id: str) -> None:
        if not isinstance(order_id, str) or not order_id.strip():
            raise ValueError("order_id must be non-empty")


class ExecutionSlicer:
    """Create reproducible lot-quantized child orders within signed collars."""

    def __init__(
        self,
        *,
        seed: int,
        min_delay_ms: int = 50,
        max_delay_ms: int = 500,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        for name, value in (
            ("min_delay_ms", min_delay_ms),
            ("max_delay_ms", max_delay_ms),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if min_delay_ms > max_delay_ms:
            raise ValueError("min_delay_ms cannot exceed max_delay_ms")
        self.seed = seed
        self.min_delay_ms = min_delay_ms
        self.max_delay_ms = max_delay_ms
        self._rng = random.Random(seed)

    def slice_order(
        self,
        approval: RiskApproval,
        instrument_spec: InstrumentSpec,
        *,
        child_count: int,
        touch_price: float | None = None,
    ) -> tuple[ExecutionSlice, ...]:
        if not isinstance(approval, RiskApproval):
            raise TypeError("approval must be a RiskApproval")
        if not isinstance(instrument_spec, InstrumentSpec):
            raise TypeError("instrument_spec must be an InstrumentSpec")
        if approval.symbol != instrument_spec.symbol:
            raise ValueError("approval symbol does not match instrument specification")
        if isinstance(child_count, bool) or not isinstance(child_count, int) or child_count < 1:
            raise ValueError("child_count must be a positive integer")
        if approval.side not in {"long", "short"}:
            raise ValueError("approval side must be 'long' or 'short'")
        if not all(
            math.isfinite(value) and value > 0
            for value in (
                approval.units,
                approval.entry_price,
                approval.collar_min_price,
                approval.collar_max_price,
            )
        ):
            raise ValueError("approval units and collar prices must be finite and positive")
        if approval.collar_min_price > approval.collar_max_price:
            raise ValueError("approval price collar is inverted")
        if approval.collar_min_price > approval.entry_price or (
            approval.entry_price > approval.collar_max_price
        ):
            raise ValueError("approved entry price lies outside its signed collar")
        if not price_is_tick_aligned(approval.entry_price, instrument_spec):
            raise ValueError("approved entry price must conform to tick_size")

        quantity_lots = Decimal(str(approval.units)) / instrument_spec.lot_step
        total_lots = quantity_lots.to_integral_value(rounding=ROUND_FLOOR)
        if quantity_lots != total_lots:
            raise ValueError("approved parent quantity must conform to lot_step")
        minimum_lots = int(instrument_spec.min_lot / instrument_spec.lot_step)
        maximum_lots = int(instrument_spec.max_lot / instrument_spec.lot_step)
        total_lots_int = int(total_lots)
        if (
            total_lots_int < child_count * minimum_lots
            or total_lots_int > child_count * maximum_lots
        ):
            raise ValueError("parent quantity cannot be divided into valid child lots")
        lot_counts = self._randomized_lot_counts(
            total_lots_int,
            child_count,
            minimum_lots,
            maximum_lots,
        )

        min_price = quantize_price(
            approval.collar_min_price,
            instrument_spec,
            "buy",
        )
        max_price = quantize_price(
            approval.collar_max_price,
            instrument_spec,
            "sell",
        )
        if min_price > max_price:
            raise ValueError("signed price collar contains no tradable ticks")
        reference = approval.entry_price if touch_price is None else touch_price
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("touch_price must be finite and positive")
        side = "buy" if approval.side == "long" else "sell"
        tick = float(instrument_spec.tick_size)
        if approval.side == "long":
            passive = min(
                reference,
                max(tick, approval.entry_price - tick),
            )
            mid = (passive + approval.entry_price) / 2
            aggressive = approval.entry_price + approval.max_slippage
        else:
            passive = max(reference, approval.entry_price + tick)
            mid = (passive + approval.entry_price) / 2
            aggressive = approval.entry_price - approval.max_slippage
        raw_prices = (passive, mid, aggressive)
        ladder_prices = tuple(
            self._clamp_to_collar(
                quantize_price(raw_price, instrument_spec, side),
                min_price,
                max_price,
                tick,
            )
            for raw_price in raw_prices
        )
        for price in ladder_prices:
            if not min_price <= price <= max_price:
                raise RuntimeError("execution ladder price escaped the signed collar")
            if not price_is_tick_aligned(price, instrument_spec):
                raise RuntimeError("execution ladder produced an off-tick price")

        return tuple(
            ExecutionSlice(
                parent_decision_id=approval.decision_id,
                child_index=index,
                child_count=child_count,
                units=float(Decimal(lots) * instrument_spec.lot_step),
                delay_ms=(
                    0
                    if index == 1
                    else self._rng.randint(self.min_delay_ms, self.max_delay_ms)
                ),
                ladder_prices=ladder_prices,
            )
            for index, lots in enumerate(lot_counts, start=1)
        )

    def _randomized_lot_counts(
        self,
        total_lots: int,
        child_count: int,
        minimum_lots: int,
        maximum_lots: int,
    ) -> list[int]:
        base = Decimal(total_lots) / Decimal(child_count)
        lower = max(
            minimum_lots,
            int((base * Decimal("0.8")).to_integral_value(rounding=ROUND_FLOOR)),
        )
        upper = min(
            maximum_lots,
            int((base * Decimal("1.2")).to_integral_value(rounding=ROUND_CEILING)),
        )
        counts = [total_lots // child_count] * child_count
        for index in range(total_lots % child_count):
            counts[index] += 1
        if any(value < lower or value > upper for value in counts):
            raise ValueError("child count cannot satisfy the +/-20% slice-size bounds")

        transfer_limit = max(
            1,
            int((base * Decimal("0.2")).to_integral_value(rounding=ROUND_FLOOR)),
        )
        for _ in range(child_count * 2):
            donors = [index for index, value in enumerate(counts) if value > lower]
            receivers = [index for index, value in enumerate(counts) if value < upper]
            if not donors or not receivers:
                break
            donor = self._rng.choice(donors)
            receiver = self._rng.choice(receivers)
            if donor == receiver:
                continue
            transfer = self._rng.randint(
                1,
                min(
                    transfer_limit,
                    counts[donor] - lower,
                    upper - counts[receiver],
                ),
            )
            counts[donor] -= transfer
            counts[receiver] += transfer
        self._rng.shuffle(counts)
        return counts

    @staticmethod
    def _clamp_to_collar(
        price: float,
        minimum: float,
        maximum: float,
        tick: float,
    ) -> float:
        value = Decimal(str(price))
        low = Decimal(str(minimum))
        high = Decimal(str(maximum))
        tick_value = Decimal(str(tick))
        if value < low:
            return float(low)
        if value > high:
            return float(high)
        clamped_ticks = (value / tick_value).to_integral_value(rounding=ROUND_FLOOR)
        clamped = clamped_ticks * tick_value
        if clamped < low:
            clamped = low
        if clamped > high:
            clamped = high
        return float(clamped)


__all__ = [
    "ConductSurveillanceGuard",
    "ConductViolationError",
    "ESCALATION_STAGES",
    "EscalationStage",
    "ExecutionSlicer",
    "ExecutionSlice",
]
