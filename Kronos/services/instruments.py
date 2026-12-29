"""Intraday instrument specifications and exact decimal quantization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from types import MappingProxyType
from typing import Mapping


def _decimal(value: Decimal | float, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number") from error
    if not result.is_finite() or result <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


def decimal_string(value: Decimal) -> str:
    """Return a stable, non-exponential representation for policy hashing."""
    return format(value.normalize(), "f")


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    asset_class: str
    tick_size: Decimal | float
    lot_step: Decimal | float
    min_lot: Decimal | float
    max_lot: Decimal | float
    max_notional_usd: Decimal | float
    contract_multiplier: Decimal | float = 1.0
    settlement_mode: str = "T+0"

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be non-empty")
        if self.symbol != self.symbol.strip():
            object.__setattr__(self, "symbol", self.symbol.strip())
        if not isinstance(self.asset_class, str) or self.asset_class not in {
            "FX",
            "METALS",
            "CRYPTO",
        }:
            raise ValueError("asset_class must be FX, METALS, or CRYPTO")
        if not isinstance(self.settlement_mode, str) or not self.settlement_mode.strip():
            raise ValueError("settlement_mode must be non-empty")
        object.__setattr__(self, "settlement_mode", self.settlement_mode.strip().upper())

        for field_name in (
            "tick_size",
            "lot_step",
            "min_lot",
            "max_lot",
            "contract_multiplier",
            "max_notional_usd",
        ):
            object.__setattr__(
                self,
                field_name,
                _decimal(getattr(self, field_name), field_name),
            )
        if self.min_lot > self.max_lot:
            raise ValueError("min_lot cannot exceed max_lot")
        if self.min_lot % self.lot_step != 0:
            raise ValueError("min_lot must be a multiple of lot_step")
        if self.max_lot < self.min_lot:
            raise ValueError("max_lot must be greater than or equal to min_lot")


DEFAULT_INSTRUMENTS: Mapping[str, InstrumentSpec] = MappingProxyType(
    {
        spec.symbol: spec
        for spec in (
            InstrumentSpec(
                symbol="XAU/USD",
                asset_class="METALS",
                tick_size=Decimal("0.01"),
                lot_step=Decimal("0.01"),
                min_lot=Decimal("0.01"),
                max_lot=Decimal("50.00"),
                contract_multiplier=Decimal("100.0"),
                settlement_mode="T+0",
                max_notional_usd=Decimal("250000.0"),
            ),
            InstrumentSpec(
                symbol="XAUUSDT",
                asset_class="METALS",
                tick_size=Decimal("0.01"),
                lot_step=Decimal("0.01"),
                min_lot=Decimal("0.01"),
                max_lot=Decimal("50.00"),
                contract_multiplier=Decimal("100.0"),
                settlement_mode="T+0",
                max_notional_usd=Decimal("250000.0"),
            ),
            InstrumentSpec(
                symbol="EUR/USD",
                asset_class="FX",
                tick_size=Decimal("0.00001"),
                lot_step=Decimal("1000.0"),
                min_lot=Decimal("1000.0"),
                max_lot=Decimal("10000000.0"),
                contract_multiplier=Decimal("1.0"),
                settlement_mode="T+0",
                max_notional_usd=Decimal("500000.0"),
            ),
            InstrumentSpec(
                symbol="BTC/USDT",
                asset_class="CRYPTO",
                tick_size=Decimal("0.01"),
                lot_step=Decimal("0.0001"),
                min_lot=Decimal("0.0001"),
                max_lot=Decimal("10.0000"),
                contract_multiplier=Decimal("1.0"),
                settlement_mode="T+0",
                max_notional_usd=Decimal("100000.0"),
            ),
        )
    }
)


def register_replay_instrument(
    spec: InstrumentSpec,
    registry: Mapping[str, InstrumentSpec] | None = None,
) -> Mapping[str, InstrumentSpec]:
    """Return a new registry containing a custom T+0 replay instrument."""
    if not isinstance(spec, InstrumentSpec):
        raise TypeError("spec must be an InstrumentSpec")
    if spec.settlement_mode != "T+0":
        raise ValueError("Intraday replay only supports T+0 instruments")
    base = DEFAULT_INSTRUMENTS if registry is None else registry
    if not isinstance(base, Mapping):
        raise TypeError("registry must be a mapping")
    if spec.symbol in base:
        raise ValueError(f"Instrument {spec.symbol!r} is already registered")
    updated = dict(base)
    updated[spec.symbol] = spec
    return MappingProxyType(updated)


def quantize_price(
    price: Decimal | float,
    spec: InstrumentSpec,
    side: str,
) -> float:
    """Round buy prices up and sell prices down to the instrument tick."""
    if not isinstance(spec, InstrumentSpec):
        raise TypeError("spec must be an InstrumentSpec")
    value = _decimal(price, "price")
    normalized_side = side.lower() if isinstance(side, str) else ""
    if normalized_side in {"buy", "long"}:
        rounding = ROUND_CEILING
    elif normalized_side in {"sell", "short"}:
        rounding = ROUND_FLOOR
    else:
        raise ValueError("side must be buy, sell, long, or short")
    ticks = (value / spec.tick_size).to_integral_value(rounding=rounding)
    return float(ticks * spec.tick_size)


def quantize_quantity(
    quantity: Decimal | float,
    spec: InstrumentSpec,
) -> float:
    """Floor a quantity to lot_step, rejecting values outside lot bounds."""
    if not isinstance(spec, InstrumentSpec):
        raise TypeError("spec must be an InstrumentSpec")
    value = _decimal(quantity, "quantity")
    if value > spec.max_lot:
        raise ValueError("quantity_exceeds_max_lot")
    lots = (value / spec.lot_step).to_integral_value(rounding=ROUND_FLOOR)
    quantized = lots * spec.lot_step
    if quantized < spec.min_lot:
        raise ValueError("quantity_below_min_lot")
    return float(quantized)


def price_is_tick_aligned(price: Decimal | float, spec: InstrumentSpec) -> bool:
    """Return whether a finite positive price is an exact tick multiple."""
    try:
        value = _decimal(price, "price")
    except ValueError:
        return False
    return value % spec.tick_size == 0


__all__ = [
    "DEFAULT_INSTRUMENTS",
    "InstrumentSpec",
    "decimal_string",
    "price_is_tick_aligned",
    "quantize_price",
    "quantize_quantity",
    "register_replay_instrument",
]
