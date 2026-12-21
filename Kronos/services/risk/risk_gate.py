"""Deterministic risk checks and signed, short-lived trade approvals."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Any
from collections.abc import Mapping

import numpy as np

from services.agents.trigger_agent import TradeProposal
from services.instruments import (
    DEFAULT_INSTRUMENTS,
    InstrumentSpec,
    decimal_string,
    price_is_tick_aligned,
    quantize_price,
    quantize_quantity,
)


def _utc_datetime(value: datetime | str) -> datetime:
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError("Timestamp must be a datetime or ISO-8601 string")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class EventBlackout:
    starts_at: datetime | str
    ends_at: datetime | str

    def contains(self, timestamp: datetime) -> bool:
        start = _utc_datetime(self.starts_at)
        end = _utc_datetime(self.ends_at)
        if end < start:
            raise ValueError("Event blackout end must not precede its start")
        return start <= timestamp <= end


@dataclass(frozen=True)
class RiskContext:
    equity: float
    daily_pnl: float
    peak_equity: float
    open_positions: int
    orders_last_minute: int
    reference_price: float
    now: datetime | str
    event_blackouts: tuple[EventBlackout, ...] = ()
    portfolio_returns: tuple[float, ...] = ()
    data_timestamp: datetime | str | None = None
    heartbeat_timestamp: datetime | str | None = None
    max_data_age_seconds: float = 300.0
    reconciliation_halted: bool = False
    open_position_risk: float = 0.0
    mtm_equity: float | None = None
    open_risk_to_stop: float = 0.0
    fx_day: str | None = None


class RiskMode(str, Enum):
    NORMAL = "NORMAL"
    REDUCE_ONLY = "REDUCE_ONLY"


MIN_PORTFOLIO_RETURN_SAMPLES = 250


@dataclass(frozen=True)
class RiskLimits:
    min_risk_pct: float = 0.0025
    max_risk_pct: float = 0.005
    daily_loss_limit_pct: float = 0.015
    max_drawdown_pct: float = 0.04
    max_open_positions: int = 5
    max_orders_per_minute: int = 10
    price_collar_pct: float = 0.02
    max_var_pct_equity: float = 0.03
    max_es_pct_equity: float = 0.05
    var_confidence: float = 0.95
    drawdown_tiers: tuple[tuple[float, float], ...] = (
        (0.01, 0.75),
        (0.02, 0.50),
        (0.03, 0.25),
    )

    def __post_init__(self) -> None:
        try:
            tiers = tuple(tuple(tier) for tier in self.drawdown_tiers)
        except TypeError as error:
            raise ValueError("drawdown_tiers must contain threshold/multiplier pairs") from error
        if any(len(tier) != 2 for tier in tiers):
            raise ValueError("drawdown_tiers must contain threshold/multiplier pairs")
        object.__setattr__(self, "drawdown_tiers", tiers)
        bounded = {
            "min_risk_pct": (self.min_risk_pct, 0, 1),
            "max_risk_pct": (self.max_risk_pct, 0, 1),
            "daily_loss_limit_pct": (self.daily_loss_limit_pct, 0, 1),
            "max_drawdown_pct": (self.max_drawdown_pct, 0, 1),
            "price_collar_pct": (self.price_collar_pct, 0, 1),
            "max_var_pct_equity": (self.max_var_pct_equity, 0, 1),
            "max_es_pct_equity": (self.max_es_pct_equity, 0, 1),
            "var_confidence": (self.var_confidence, 0, 1),
        }
        for name, (value, lower, upper) in bounded.items():
            if not math.isfinite(value) or not lower < value < upper:
                raise ValueError(f"{name} must be finite and between {lower} and {upper}")
        if self.min_risk_pct > self.max_risk_pct:
            raise ValueError("min_risk_pct cannot exceed max_risk_pct")
        if (
            isinstance(self.max_open_positions, bool)
            or isinstance(self.max_orders_per_minute, bool)
            or not isinstance(self.max_open_positions, int)
            or not isinstance(self.max_orders_per_minute, int)
            or self.max_open_positions < 1
            or self.max_orders_per_minute < 1
        ):
            raise ValueError("Position and order limits must be positive")
        prior_threshold = 0.0
        for threshold, multiplier in self.drawdown_tiers:
            if (
                not math.isfinite(threshold)
                or not math.isfinite(multiplier)
                or not 0 < threshold < self.max_drawdown_pct
                or not 0 < multiplier <= 1
                or threshold <= prior_threshold
            ):
                raise ValueError("Drawdown tiers must be increasing valid thresholds")
            prior_threshold = threshold


def compute_limits_digest(
    limits: RiskLimits,
    instrument_specs: Mapping[str, InstrumentSpec] | None = None,
) -> str:
    if not isinstance(limits, RiskLimits):
        raise TypeError("limits must be a RiskLimits instance")
    active_specs = DEFAULT_INSTRUMENTS if instrument_specs is None else instrument_specs
    instrument_values = {
        symbol: {
            "asset_class": spec.asset_class,
            "contract_multiplier": decimal_string(spec.contract_multiplier),
            "lot_step": decimal_string(spec.lot_step),
            "max_lot": decimal_string(spec.max_lot),
            "max_notional_usd": decimal_string(spec.max_notional_usd),
            "min_lot": decimal_string(spec.min_lot),
            "settlement_mode": spec.settlement_mode,
            "tick_size": decimal_string(spec.tick_size),
        }
        for symbol, spec in sorted(active_specs.items())
    }
    canonical = json.dumps(
        {"instruments": instrument_values, "limits": asdict(limits)},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RiskApproval:
    decision_id: str
    symbol: str
    side: str
    units: float
    entry_price: float
    stop: float
    target: float
    collar_min_price: float
    collar_max_price: float
    expires_at: datetime
    max_slippage: float
    signature: str

    def signed_fields(self) -> dict[str, Any]:
        fields = asdict(self)
        fields.pop("signature")
        fields["expires_at"] = _utc_datetime(self.expires_at).isoformat()
        return fields


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    approval: RiskApproval | None
    rejection_reasons: tuple[str, ...]
    units: float
    risk_amount: float
    portfolio_var: float | None
    portfolio_es: float | None
    mode: RiskMode = RiskMode.NORMAL


class RiskGate:
    """Apply deterministic limits and issue HMAC-authenticated approvals."""

    def __init__(
        self,
        secret_key: bytes,
        *,
        limits: RiskLimits | None = None,
        instrument_specs: Mapping[str, InstrumentSpec] | None = None,
        approval_ttl: timedelta = timedelta(seconds=30),
        minimum_history: int = MIN_PORTFOLIO_RETURN_SAMPLES,
    ) -> None:
        if not isinstance(secret_key, bytes) or len(secret_key) < 32:
            raise ValueError("secret_key must contain at least 32 bytes")
        if approval_ttl <= timedelta(0):
            raise ValueError("approval_ttl must be positive")
        if isinstance(minimum_history, bool) or not isinstance(minimum_history, int) or minimum_history < 1:
            raise ValueError("minimum_history must be a positive integer")
        if limits is not None and not isinstance(limits, RiskLimits):
            raise TypeError("limits must be a RiskLimits instance")
        active_specs = DEFAULT_INSTRUMENTS if instrument_specs is None else instrument_specs
        if not isinstance(active_specs, Mapping):
            raise TypeError("instrument_specs must be a mapping")
        if any(
            not isinstance(symbol, str)
            or not isinstance(spec, InstrumentSpec)
            or symbol != spec.symbol
            for symbol, spec in active_specs.items()
        ):
            raise ValueError("instrument_specs keys must match InstrumentSpec symbols")
        self._secret_key = bytes(secret_key)
        self._limits = limits if limits is not None else RiskLimits()
        self._instrument_specs = MappingProxyType(dict(active_specs))
        self.approval_ttl = approval_ttl
        self.minimum_history = minimum_history
        self._limits_digest = self._compute_limits_digest()

    @property
    def limits(self) -> RiskLimits:
        return self._limits

    @property
    def instrument_specs(self) -> Mapping[str, InstrumentSpec]:
        return self._instrument_specs

    @property
    def limits_digest(self) -> str:
        return self._limits_digest

    def get_instrument_spec(self, symbol: str) -> InstrumentSpec | None:
        return self._instrument_specs.get(symbol.strip() if isinstance(symbol, str) else "")

    def _compute_limits_digest(self) -> str:
        return compute_limits_digest(self._limits, self._instrument_specs)

    def evaluate(
        self,
        proposal: TradeProposal,
        context: RiskContext,
        *,
        decision_id: str,
        symbol: str,
        risk_pct: float = 0.0025,
        contract_value: float = 1.0,
        max_slippage: float,
    ) -> RiskDecision:
        """Return a veto or a signed approval; no proposal mutation is permitted."""
        if not isinstance(proposal, TradeProposal):
            raise TypeError("proposal must be a TradeProposal")
        if not isinstance(context, RiskContext):
            raise TypeError("context must be a RiskContext")
        if not isinstance(decision_id, str) or not decision_id.strip():
            raise ValueError("decision_id must be non-empty")
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be non-empty")
        symbol = symbol.strip()
        instrument_spec = self._instrument_specs.get(symbol)
        if instrument_spec is None:
            return self._rejection("instrument_not_approved")
        if instrument_spec.settlement_mode != "T+0":
            return self._rejection("instrument_not_intraday_eligible")
        numeric = {
            "equity": context.equity,
            "daily_pnl": context.daily_pnl,
            "peak_equity": context.peak_equity,
            "reference_price": context.reference_price,
            "open_position_risk": context.open_position_risk,
            "risk_pct": risk_pct,
            "contract_value": contract_value,
            "max_slippage": max_slippage,
        }
        for name, value in numeric.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if context.open_position_risk < 0:
            raise ValueError("open_position_risk must be non-negative")
        if context.equity <= 0 or context.peak_equity <= 0:
            raise ValueError("equity and peak_equity must be positive")
        if context.reference_price <= 0 or contract_value <= 0:
            raise ValueError("reference_price and contract_value must be positive")
        if not self.limits.min_risk_pct <= risk_pct <= self.limits.max_risk_pct:
            raise ValueError(
                f"risk_pct must be between {self.limits.min_risk_pct} "
                f"and {self.limits.max_risk_pct}"
            )
        if max_slippage < 0:
            raise ValueError("max_slippage must be non-negative")
        if context.open_positions < 0 or context.orders_last_minute < 0:
            raise ValueError("Position and order counts cannot be negative")

        try:
            now = _utc_datetime(context.now)
        except (TypeError, ValueError, OverflowError):
            return RiskDecision(
                approved=False,
                approval=None,
                rejection_reasons=("evaluation_timestamp_invalid",),
                units=0.0,
                risk_amount=0.0,
                portfolio_var=None,
                portfolio_es=None,
                mode=RiskMode.REDUCE_ONLY,
            )
        freshness_reasons = self._freshness_reasons(context, now)
        if freshness_reasons:
            return RiskDecision(
                approved=False,
                approval=None,
                rejection_reasons=tuple(freshness_reasons),
                units=0.0,
                risk_amount=0.0,
                portfolio_var=None,
                portfolio_es=None,
                mode=RiskMode.REDUCE_ONLY,
            )
        if context.reconciliation_halted:
            return RiskDecision(
                approved=False,
                approval=None,
                rejection_reasons=("reconciliation_halted",),
                units=0.0,
                risk_amount=0.0,
                portfolio_var=None,
                portfolio_es=None,
                mode=RiskMode.REDUCE_ONLY,
            )
        self._validate_proposal(proposal)
        proposal_prices = (
            *proposal.entry_zone,
            proposal.invalidation_level,
            proposal.target_level,
        )
        if not all(
            price_is_tick_aligned(price, instrument_spec)
            for price in proposal_prices
        ):
            return self._rejection("price_not_on_tick")
        entry_price = sum(proposal.entry_zone) / 2
        entry_price = quantize_price(entry_price, instrument_spec, proposal.side)
        stop_distance = (
            entry_price - proposal.invalidation_level
            if proposal.side == "long"
            else proposal.invalidation_level - entry_price
        )
        if stop_distance <= 0:
            raise ValueError("Proposal stop must have a positive distance from entry")

        mtm_equity = context.mtm_equity if context.mtm_equity is not None else context.equity
        mtm_equity = max(1e-12, mtm_equity)
        current_drawdown = max(0.0, (context.peak_equity - mtm_equity) / context.peak_equity)
        multiplier = 1.0
        for threshold, tier_multiplier in self.limits.drawdown_tiers:
            if current_drawdown >= threshold:
                multiplier = tier_multiplier
        effective_contract_value = contract_value * float(
            instrument_spec.contract_multiplier
        )
        denominator = stop_distance * effective_contract_value
        if not math.isfinite(denominator) or denominator <= 0:
            raise ValueError("stop_distance * contract_value must be finite and positive")
        effective_risk_pct = risk_pct * multiplier
        risk_amount = context.equity * effective_risk_pct
        if not math.isfinite(risk_amount) or risk_amount <= 0:
            raise ValueError("Calculated risk amount must be finite and positive")
        proposed_units = risk_amount / denominator
        if not math.isfinite(proposed_units) or proposed_units <= 0:
            raise ValueError("Calculated position size must be finite and positive")
        try:
            units = quantize_quantity(proposed_units, instrument_spec)
        except ValueError as error:
            return self._rejection(str(error))
        while units * denominator > risk_amount:
            if units <= float(instrument_spec.min_lot):
                return self._rejection("quantized_quantity_exceeds_risk_budget")
            units = quantize_quantity(
                math.nextafter(units, 0.0),
                instrument_spec,
            )
        notional = (
            Decimal(str(units))
            * Decimal(str(max(proposal.entry_zone)))
            * instrument_spec.contract_multiplier
        )
        if notional > instrument_spec.max_notional_usd:
            return self._rejection("max_notional_usd_exceeded")
        proposed_loss = units * stop_distance * effective_contract_value
        if len(context.portfolio_returns) < self.minimum_history:
            return RiskDecision(
                approved=False,
                approval=None,
                rejection_reasons=("insufficient_history",),
                units=0.0,
                risk_amount=0.0,
                portfolio_var=None,
                portfolio_es=None,
                mode=RiskMode.REDUCE_ONLY,
            )
        portfolio_var, portfolio_es = self._portfolio_var_es(context, proposed_loss)

        reasons = []
        mtm_daily_pnl = context.daily_pnl + (mtm_equity - context.equity)
        if mtm_daily_pnl <= -context.equity * self.limits.daily_loss_limit_pct:
            reasons.append("daily_loss_limit_exceeded")
        if current_drawdown >= self.limits.max_drawdown_pct:
            reasons.append("maximum_drawdown_exceeded")
        if context.open_positions >= self.limits.max_open_positions:
            reasons.append("maximum_open_positions_reached")
        if context.orders_last_minute >= self.limits.max_orders_per_minute:
            reasons.append("maximum_orders_per_minute_reached")
        if any(
            not isinstance(window, EventBlackout)
            for window in context.event_blackouts
        ):
            raise TypeError("event_blackouts must contain EventBlackout values")
        if any(window.contains(now) for window in context.event_blackouts):
            reasons.append("event_blackout_active")
        collar_low = context.reference_price * (1 - self.limits.price_collar_pct)
        collar_high = context.reference_price * (1 + self.limits.price_collar_pct)
        collar_min_price = quantize_price(collar_low, instrument_spec, "buy")
        collar_max_price = quantize_price(collar_high, instrument_spec, "sell")
        if (
            proposal.entry_zone[0] < collar_low
            or proposal.entry_zone[1] > collar_high
        ):
            reasons.append("price_collar_breached")
        if collar_min_price > collar_max_price:
            reasons.append("price_collar_has_no_valid_ticks")
        if portfolio_var > context.equity * self.limits.max_var_pct_equity:
            reasons.append("portfolio_var_limit_exceeded")
        if portfolio_es > context.equity * self.limits.max_es_pct_equity:
            reasons.append("portfolio_es_limit_exceeded")

        if reasons:
            return RiskDecision(
                approved=False,
                approval=None,
                rejection_reasons=tuple(reasons),
                units=0.0,
                risk_amount=0.0,
                portfolio_var=portfolio_var,
                portfolio_es=portfolio_es,
            )

        approval = RiskApproval(
            decision_id=decision_id,
            symbol=symbol,
            side=proposal.side,
            units=units,
            entry_price=entry_price,
            stop=proposal.invalidation_level,
            target=proposal.target_level,
            collar_min_price=collar_min_price,
            collar_max_price=collar_max_price,
            expires_at=now + self.approval_ttl,
            max_slippage=max_slippage,
            signature="",
        )
        approval = RiskApproval(
            **{
                **approval.__dict__,
                "signature": self._signature(approval.signed_fields()),
            }
        )
        return RiskDecision(
            approved=True,
            approval=approval,
            rejection_reasons=(),
            units=units,
            risk_amount=proposed_loss,
            portfolio_var=portfolio_var,
            portfolio_es=portfolio_es,
        )

    def verify_approval(
        self,
        approval: RiskApproval,
        *,
        now: datetime | str | None = None,
    ) -> bool:
        """Check field integrity and expiry before broker submission."""
        if not isinstance(approval, RiskApproval) or not approval.signature:
            return False
        try:
            current_time = _utc_datetime(now or datetime.now(timezone.utc))
            expiry = _utc_datetime(approval.expires_at)
            expected = self._signature(approval.signed_fields())
        except (TypeError, ValueError, OverflowError):
            return False
        return current_time < expiry and hmac.compare_digest(expected, approval.signature)

    def _signature(self, fields: dict[str, Any]) -> str:
        canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hmac.new(
            self._secret_key,
            canonical.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    @staticmethod
    def _rejection(reason: str) -> RiskDecision:
        return RiskDecision(
            approved=False,
            approval=None,
            rejection_reasons=(reason,),
            units=0.0,
            risk_amount=0.0,
            portfolio_var=None,
            portfolio_es=None,
        )

    def _portfolio_var_es(
        self,
        context: RiskContext,
        proposed_loss: float,
    ) -> tuple[float, float]:
        returns = np.asarray(context.portfolio_returns, dtype=float)
        if returns.ndim != 1:
            raise ValueError("portfolio_returns must be a one-dimensional sequence")
        if returns.size < self.minimum_history:
            raise ValueError(
                "portfolio_returns must contain at least "
                f"{self.minimum_history} observations"
            )
        if not np.isfinite(returns).all():
            raise ValueError("portfolio_returns must contain only finite values")
        losses = -returns * context.equity
        if not np.isfinite(losses).all():
            raise ValueError("Portfolio return losses must be finite")
        var = float(np.quantile(losses, self.limits.var_confidence, method="higher"))
        tail_losses = losses[losses >= var]
        es = float(np.mean(tail_losses))
        open_risk = max(
            context.open_position_risk,
            context.open_risk_to_stop,
        )
        cumulative_risk = open_risk + proposed_loss
        return (
            max(0.0, var) + cumulative_risk,
            max(0.0, es) + cumulative_risk,
        )

    @staticmethod
    def _freshness_reasons(context: RiskContext, now: datetime) -> list[str]:
        reasons = []
        max_age = context.max_data_age_seconds
        try:
            valid_max_age = math.isfinite(max_age) and max_age > 0
        except TypeError:
            valid_max_age = False
        if not valid_max_age:
            return ["invalid_max_data_age_seconds"]

        for field_name, missing_reason, stale_reason in (
            ("data_timestamp", "market_data_timestamp_missing", "market_data_stale"),
            ("heartbeat_timestamp", "heartbeat_missing", "heartbeat_stale"),
        ):
            value = getattr(context, field_name)
            if value is None:
                reasons.append(missing_reason)
                continue
            try:
                timestamp = _utc_datetime(value)
            except (TypeError, ValueError, OverflowError):
                reasons.append(f"{field_name}_invalid")
                continue
            age_seconds = (now - timestamp).total_seconds()
            if age_seconds < 0:
                reasons.append(f"{field_name}_in_future")
            elif age_seconds > max_age:
                reasons.append(stale_reason)
        return reasons

    @staticmethod
    def _validate_proposal(proposal: TradeProposal) -> None:
        if proposal.side not in ("long", "short"):
            raise ValueError("Proposal side must be 'long' or 'short'")
        if len(proposal.entry_zone) != 2:
            raise ValueError("entry_zone must contain two prices")
        values = (
            *proposal.entry_zone,
            proposal.invalidation_level,
            proposal.target_level,
            proposal.risk_reward_ratio,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Proposal prices and risk/reward must be finite")
        low, high = proposal.entry_zone
        if low <= 0 or high < low or proposal.invalidation_level <= 0 or proposal.target_level <= 0:
            raise ValueError("Proposal prices must be positive and entry_zone ordered")
        if proposal.side == "long" and not (
            proposal.invalidation_level < low <= high < proposal.target_level
        ):
            raise ValueError("Long proposal must have stop < entry zone < target")
        if proposal.side == "short" and not (
            proposal.target_level < low <= high < proposal.invalidation_level
        ):
            raise ValueError("Short proposal must have target < entry zone < stop")
        if proposal.risk_reward_ratio <= 0:
            raise ValueError("risk_reward_ratio must be positive")


__all__ = [
    "EventBlackout",
    "RiskApproval",
    "RiskContext",
    "RiskDecision",
    "RiskGate",
    "RiskLimits",
    "RiskMode",
    "compute_limits_digest",
]
