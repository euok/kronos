"""Implementation Shortfall and post-fill markout tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


_COMPONENTS = (
    "delay_cost",
    "execution_cost",
    "explicit_fees",
    "opportunity_cost",
)
_MARKOUT_HORIZONS = (1, 3, 6)


def _finite_positive(value: float, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if isinstance(value, bool) or not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


def _finite_nonnegative(value: float, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite and non-negative") from error
    if isinstance(value, bool) or not math.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return normalized


@dataclass(frozen=True)
class TradeTCARecord:
    """A single order's four-component Implementation Shortfall record."""

    decision_price: float
    arrival_price: float
    target_qty: float
    filled_qty: float
    avg_fill_price: float | None
    explicit_fees: float
    end_of_window_price: float
    side: str
    contract_multiplier: float = 1.0
    symbol: str = ""
    decision_id: str = ""
    post_fill_closes: tuple[float, ...] = ()
    delay_cost_usd: float = field(init=False)
    execution_cost_usd: float = field(init=False)
    explicit_fees_usd: float = field(init=False)
    opportunity_cost_usd: float = field(init=False)
    total_is_usd: float = field(init=False)
    benchmark_notional_usd: float = field(init=False)
    delay_cost_bps: float = field(init=False)
    execution_cost_bps: float = field(init=False)
    explicit_fees_bps: float = field(init=False)
    opportunity_cost_bps: float = field(init=False)
    total_is_bps: float = field(init=False)
    execution_slippage_bps: float | None = field(init=False)
    markout_1bar_bps: float | None = field(init=False)
    markout_3bar_bps: float | None = field(init=False)
    markout_6bar_bps: float | None = field(init=False)

    def __post_init__(self) -> None:
        decision_price = _finite_positive(self.decision_price, "decision_price")
        arrival_price = _finite_positive(self.arrival_price, "arrival_price")
        end_price = _finite_positive(self.end_of_window_price, "end_of_window_price")
        target_qty = _finite_positive(self.target_qty, "target_qty")
        filled_qty = _finite_nonnegative(self.filled_qty, "filled_qty")
        multiplier = _finite_positive(self.contract_multiplier, "contract_multiplier")
        fees = _finite_nonnegative(self.explicit_fees, "explicit_fees")
        if filled_qty > target_qty:
            raise ValueError("filled_qty cannot exceed target_qty")
        side = self.side.upper() if isinstance(self.side, str) else ""
        if side in {"LONG", "BUY"}:
            side = "BUY"
            side_sign = 1.0
        elif side in {"SHORT", "SELL"}:
            side = "SELL"
            side_sign = -1.0
        else:
            raise ValueError("side must be BUY, SELL, long, or short")
        if filled_qty and self.avg_fill_price is None:
            raise ValueError("avg_fill_price is required when quantity was filled")
        if not filled_qty and self.avg_fill_price is not None:
            _finite_positive(self.avg_fill_price, "avg_fill_price")
        avg_fill_price = (
            _finite_positive(self.avg_fill_price, "avg_fill_price")
            if self.avg_fill_price is not None
            else None
        )
        closes = tuple(
            _finite_positive(close, "post_fill_closes")
            for close in self.post_fill_closes
        )

        benchmark = decision_price * target_qty * multiplier
        delay_cost = (
            side_sign
            * (arrival_price - decision_price)
            * filled_qty
            * multiplier
        )
        execution_cost = (
            side_sign * (avg_fill_price - arrival_price) * filled_qty * multiplier
            if avg_fill_price is not None
            else 0.0
        )
        opportunity_cost = max(
            0.0,
            side_sign
            * (end_price - decision_price)
            * (target_qty - filled_qty)
            * multiplier,
        )
        total = sum((delay_cost, execution_cost, fees, opportunity_cost))

        object.__setattr__(self, "decision_price", decision_price)
        object.__setattr__(self, "arrival_price", arrival_price)
        object.__setattr__(self, "target_qty", target_qty)
        object.__setattr__(self, "filled_qty", filled_qty)
        object.__setattr__(self, "avg_fill_price", avg_fill_price)
        object.__setattr__(self, "explicit_fees", fees)
        object.__setattr__(self, "end_of_window_price", end_price)
        object.__setattr__(self, "contract_multiplier", multiplier)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "post_fill_closes", closes)
        object.__setattr__(self, "delay_cost_usd", delay_cost)
        object.__setattr__(self, "execution_cost_usd", execution_cost)
        object.__setattr__(self, "explicit_fees_usd", fees)
        object.__setattr__(self, "opportunity_cost_usd", opportunity_cost)
        object.__setattr__(self, "total_is_usd", total)
        object.__setattr__(self, "benchmark_notional_usd", benchmark)

        for name, value in (
            ("delay_cost_bps", delay_cost),
            ("execution_cost_bps", execution_cost),
            ("explicit_fees_bps", fees),
            ("opportunity_cost_bps", opportunity_cost),
            ("total_is_bps", total),
        ):
            object.__setattr__(self, name, value / benchmark * 10_000.0)
        object.__setattr__(
            self,
            "execution_slippage_bps",
            (
                side_sign * (avg_fill_price - arrival_price) / arrival_price * 10_000.0
                if avg_fill_price is not None
                else None
            ),
        )
        for horizon in _MARKOUT_HORIZONS:
            close = closes[horizon - 1] if len(closes) >= horizon else None
            markout = (
                side_sign * (close - avg_fill_price) / avg_fill_price * 10_000.0
                if close is not None and avg_fill_price is not None
                else None
            )
            object.__setattr__(self, f"markout_{horizon}bar_bps", markout)


class TCATracker:
    """Collect immutable trade TCA records and produce notional-weighted metrics."""

    def __init__(self) -> None:
        self._records: list[TradeTCARecord] = []

    @property
    def records(self) -> tuple[TradeTCARecord, ...]:
        return tuple(self._records)

    def record(self, **values: object) -> TradeTCARecord:
        record = TradeTCARecord(**values)
        self._records.append(record)
        return record

    def aggregate_metrics(self) -> dict[str, float | int | None]:
        return self.aggregate_records(self._records)

    @staticmethod
    def aggregate_records(
        records: Iterable[TradeTCARecord | Mapping[str, object]],
    ) -> dict[str, float | int | None]:
        items = list(records)
        benchmark = sum(
            float(item["benchmark_notional_usd"])
            if isinstance(item, Mapping)
            else item.benchmark_notional_usd
            for item in items
        )
        metrics: dict[str, float | int | None] = {
            "trade_count": len(items),
            "benchmark_notional_usd": benchmark,
        }
        total_usd = 0.0
        for component in _COMPONENTS:
            usd_name = f"{component}_usd"
            values = [
                float(item[usd_name])
                if isinstance(item, Mapping)
                else float(getattr(item, usd_name))
                for item in items
            ]
            amount = sum(values)
            metrics[f"{component}_usd"] = amount
            metrics[f"{component}_bps"] = (
                amount / benchmark * 10_000.0 if benchmark else 0.0
            )
            total_usd += amount
        metrics["total_is_usd"] = total_usd
        metrics["total_is_bps"] = (
            total_usd / benchmark * 10_000.0 if benchmark else 0.0
        )
        for horizon in _MARKOUT_HORIZONS:
            key = f"markout_{horizon}bar_bps"
            values = []
            for item in items:
                value = (
                    item.get(key)
                    if isinstance(item, Mapping)
                    else getattr(item, key)
                )
                if value is not None:
                    values.append(float(value))
            metrics[key] = sum(values) / len(values) if values else None
            metrics[f"{key}_samples"] = len(values)
        return metrics


@dataclass(frozen=True)
class SlippageCalibrationSnapshot:
    previous_expected_bps: float
    updated_expected_bps: float
    sample_count: int


class SlippageCalibrator:
    """Guard expected slippage updates using realized TCA samples and rollback."""

    def __init__(
        self,
        *,
        initial_expected_bps: float = 0.0,
        min_samples: int = 5,
        max_step_bps: float = 1.0,
    ) -> None:
        if (
            isinstance(min_samples, bool)
            or not isinstance(min_samples, int)
            or min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer")
        self._expected_slippage_bps = _finite_nonnegative(
            initial_expected_bps,
            "initial_expected_bps",
        )
        self.min_samples = min_samples
        self.max_step_bps = _finite_positive(max_step_bps, "max_step_bps")
        self._snapshots: list[SlippageCalibrationSnapshot] = []

    @property
    def expected_slippage_bps(self) -> float:
        return self._expected_slippage_bps

    @property
    def snapshots(self) -> tuple[SlippageCalibrationSnapshot, ...]:
        return tuple(self._snapshots)

    def update(self, records: Iterable[TradeTCARecord]) -> float:
        samples = tuple(records)
        if any(not isinstance(record, TradeTCARecord) for record in samples):
            raise TypeError("records must contain only TradeTCARecord values")
        realized = [
            max(0.0, record.execution_slippage_bps)
            for record in samples
            if record.execution_slippage_bps is not None
        ]
        if len(realized) < self.min_samples:
            return self._expected_slippage_bps
        target = sum(realized) / len(realized)
        delta = max(
            -self.max_step_bps,
            min(self.max_step_bps, target - self._expected_slippage_bps),
        )
        updated = max(0.0, self._expected_slippage_bps + delta)
        snapshot = SlippageCalibrationSnapshot(
            previous_expected_bps=self._expected_slippage_bps,
            updated_expected_bps=updated,
            sample_count=len(realized),
        )
        self._snapshots.append(snapshot)
        self._expected_slippage_bps = updated
        return updated

    def rollback(self) -> float:
        if not self._snapshots:
            raise RuntimeError("No slippage calibration snapshot is available")
        snapshot = self._snapshots.pop()
        self._expected_slippage_bps = snapshot.previous_expected_bps
        return self._expected_slippage_bps


__all__ = [
    "SlippageCalibrationSnapshot",
    "SlippageCalibrator",
    "TCATracker",
    "TradeTCARecord",
]
