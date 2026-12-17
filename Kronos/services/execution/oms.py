"""Approval-gated execution, mock brokerage, and order reconciliation."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable, Iterable

from services.risk.risk_gate import RiskApproval, RiskGate


LOGGER = logging.getLogger(__name__)


class OrderState(str, Enum):
    PENDING = "Pending"
    NEW = "New"
    PARTIAL = "Partial"
    FILLED = "Filled"
    CANCELED = "Canceled"
    REJECTED = "Rejected"
    UNKNOWN = "Unknown"


ACTIVE_ORDER_STATES = frozenset(
    {
        OrderState.PENDING,
        OrderState.NEW,
        OrderState.PARTIAL,
        OrderState.UNKNOWN,
    }
)


@dataclass(frozen=True)
class BrokerOrder:
    order_id: str
    decision_id: str
    symbol: str
    side: str
    units: float
    filled_units: float
    entry_price: float
    stop_loss: float
    take_profit: float
    max_slippage: float
    state: OrderState
    server_side_protection: bool
    average_fill_price: float | None = None


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    side: str
    units: float


@dataclass(frozen=True)
class ExecutionOrder:
    order_id: str
    decision_id: str
    symbol: str
    side: str
    units: float
    filled_units: float
    entry_price: float
    stop_loss: float
    take_profit: float
    max_slippage: float
    state: OrderState
    server_side_protection: bool
    average_fill_price: float | None = None


@dataclass(frozen=True)
class ReconciliationResult:
    positions_match: bool
    local_positions: tuple[BrokerPosition, ...]
    broker_positions: tuple[BrokerPosition, ...]
    updated_order_ids: tuple[str, ...]
    orders_match: bool = True
    divergences: tuple[str, ...] = ()


@dataclass(frozen=True)
class KillSwitchResult:
    canceled_order_ids: tuple[str, ...]
    flattened_positions: tuple[BrokerPosition, ...]


class InvalidApprovalError(ValueError):
    """Raised when an approval is absent, invalid, altered, or expired."""


class DuplicateDecisionError(ValueError):
    """Raised when a decision is submitted more than once."""


class KillSwitchExecutionError(RuntimeError):
    """Reports broker operations that failed during a global kill switch."""


class ReconciliationHaltedError(InvalidApprovalError):
    """Raised when broker truth is not safe for new risk-increasing orders."""


class BrokerSubmissionUnknownError(RuntimeError):
    """The broker may have accepted an order, but the response is uncertain."""


class BrokerRequestRejectedError(RuntimeError):
    """The broker definitively rejected an order request."""


class BrokerAdapter(ABC):
    """Broker contract; protective stop and target must be broker-side."""

    @abstractmethod
    def place_order(self, order_id: str, approval: RiskApproval) -> BrokerOrder:
        """Submit an order with stop-loss and take-profit attached server-side."""

    @abstractmethod
    def list_orders(self) -> tuple[BrokerOrder, ...]:
        """Return broker order truth."""

    @abstractmethod
    def list_positions(self) -> tuple[BrokerPosition, ...]:
        """Return broker position truth."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> None:
        """Cancel an active broker order."""

    @abstractmethod
    def flatten_position(self, position: BrokerPosition) -> None:
        """Close the specified broker position."""


class MockBroker(BrokerAdapter):
    """Deterministic in-memory broker for paper and replay workflows."""

    def __init__(
        self,
        *,
        initial_equity: float = 100_000.0,
        auto_fill: bool = True,
        auto_ack: bool = True,
        fill_price_provider: Callable[[RiskApproval], float] | None = None,
    ) -> None:
        if not math.isfinite(initial_equity) or initial_equity <= 0:
            raise ValueError("initial_equity must be finite and positive")
        if auto_fill and not auto_ack:
            raise ValueError("auto_fill requires auto_ack")
        self.initial_equity = float(initial_equity)
        self.auto_fill = auto_fill
        self.auto_ack = auto_ack
        if fill_price_provider is not None and not callable(fill_price_provider):
            raise TypeError("fill_price_provider must be callable")
        self.fill_price_provider = fill_price_provider
        self._orders: dict[str, BrokerOrder] = {}
        self._positions: dict[str, BrokerPosition] = {}
        self._lock = threading.RLock()
        self.place_order_calls = 0

    def place_order(self, order_id: str, approval: RiskApproval) -> BrokerOrder:
        with self._lock:
            if order_id in self._orders:
                raise DuplicateDecisionError(f"Broker already has order {order_id}")
            self.place_order_calls += 1
            order = BrokerOrder(
                order_id=order_id,
                decision_id=approval.decision_id,
                symbol=approval.symbol,
                side=approval.side,
                units=approval.units,
                filled_units=0.0,
                entry_price=approval.entry_price,
                stop_loss=approval.stop,
                take_profit=approval.target,
                max_slippage=approval.max_slippage,
                state=OrderState.PENDING,
                server_side_protection=True,
            )
            self._orders[order_id] = order
            if self.auto_ack:
                order = self.acknowledge_order(order_id)
            if self.auto_fill:
                fill_price = (
                    self.fill_price_provider(approval)
                    if self.fill_price_provider is not None
                    else approval.entry_price
                )
                return self.fill_order(
                    order_id,
                    approval.units,
                    fill_price=fill_price,
                )
            return order

    def acknowledge_order(self, order_id: str) -> BrokerOrder:
        """Acknowledge a pending order and transition it to New."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                raise KeyError(f"Unknown order {order_id}")
            if order.state is not OrderState.PENDING:
                raise ValueError(f"Order {order_id} is not pending")
            acknowledged = BrokerOrder(
                **{**order.__dict__, "state": OrderState.NEW}
            )
            self._orders[order_id] = acknowledged
            return acknowledged

    def fill_order(
        self,
        order_id: str,
        units: float,
        *,
        fill_price: float | None = None,
    ) -> BrokerOrder:
        """Apply a deterministic partial or full fill to an active mock order."""
        if not math.isfinite(units) or units <= 0:
            raise ValueError("Fill units must be finite and positive")
        if fill_price is not None and (not math.isfinite(fill_price) or fill_price <= 0):
            raise ValueError("Fill price must be finite and positive")
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                raise KeyError(f"Unknown order {order_id}")
            if order.state not in {OrderState.NEW, OrderState.PARTIAL}:
                raise ValueError(f"Order {order_id} is not acknowledged and active")
            remaining = order.units - order.filled_units
            if units > remaining:
                raise ValueError("Fill cannot exceed remaining order units")
            filled_units = order.filled_units + units
            observed_fill_price = order.entry_price if fill_price is None else fill_price
            prior_fill_value = (
                order.average_fill_price * order.filled_units
                if order.average_fill_price is not None
                else 0.0
            )
            average_fill_price = (
                prior_fill_value + observed_fill_price * units
            ) / filled_units
            state = (
                OrderState.FILLED
                if math.isclose(filled_units, order.units, rel_tol=1e-12)
                else OrderState.PARTIAL
            )
            updated = BrokerOrder(
                **{
                    **order.__dict__,
                    "filled_units": filled_units,
                    "state": state,
                    "average_fill_price": average_fill_price,
                }
            )
            self._orders[order_id] = updated
            self._apply_position_fill(updated.side, updated.symbol, units)
            return updated

    def reject_order(self, order_id: str) -> BrokerOrder:
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                raise KeyError(f"Unknown order {order_id}")
            if order.state not in ACTIVE_ORDER_STATES:
                raise ValueError(f"Order {order_id} is not active")
            rejected = BrokerOrder(**{**order.__dict__, "state": OrderState.REJECTED})
            self._orders[order_id] = rejected
            return rejected

    def list_orders(self) -> tuple[BrokerOrder, ...]:
        with self._lock:
            return tuple(self._orders.values())

    def list_positions(self) -> tuple[BrokerPosition, ...]:
        with self._lock:
            return tuple(self._positions.values())

    def cancel_order(self, order_id: str) -> None:
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                raise KeyError(f"Unknown order {order_id}")
            if order.state not in ACTIVE_ORDER_STATES:
                return
            self._orders[order_id] = BrokerOrder(
                **{**order.__dict__, "state": OrderState.CANCELED}
            )

    def flatten_position(self, position: BrokerPosition) -> None:
        with self._lock:
            current = self._positions.get(position.symbol)
            if current is None:
                return
            if current.side != position.side or not math.isclose(
                current.units, position.units, rel_tol=1e-12
            ):
                raise ValueError("Position changed before flatten request")
            del self._positions[position.symbol]

    def _apply_position_fill(self, side: str, symbol: str, units: float) -> None:
        signed_units = units if side == "long" else -units
        current = self._positions.get(symbol)
        if current is not None:
            signed_units += current.units if current.side == "long" else -current.units
        if math.isclose(signed_units, 0.0, abs_tol=1e-12):
            self._positions.pop(symbol, None)
        else:
            self._positions[symbol] = BrokerPosition(
                symbol,
                "long" if signed_units > 0 else "short",
                abs(signed_units),
            )

    def apply_exit_fill(self, symbol: str, side: str, units: float) -> None:
        """Apply a replay exit fill to the net broker position."""
        if side not in {"long", "short"}:
            raise ValueError("side must be 'long' or 'short'")
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be non-empty")
        if not math.isfinite(units) or units <= 0:
            raise ValueError("Exit fill units must be finite and positive")
        with self._lock:
            exit_side = "short" if side == "long" else "long"
            self._apply_position_fill(exit_side, symbol, units)


class OrderManagementSystem:
    """Submit only signed risk approvals and reconcile against broker truth."""

    def __init__(
        self,
        risk_gate: RiskGate,
        broker: BrokerAdapter,
        *,
        reconciliation_interval: float = 5.0,
        auto_reconcile: bool = True,
        conduct_guard=None,
    ) -> None:
        if not isinstance(risk_gate, RiskGate):
            raise TypeError("risk_gate must be a RiskGate")
        if not isinstance(broker, BrokerAdapter):
            raise TypeError("broker must implement BrokerAdapter")
        if not math.isfinite(reconciliation_interval) or reconciliation_interval <= 0:
            raise ValueError("reconciliation_interval must be finite and positive")
        self.risk_gate = risk_gate
        self.broker = broker
        self.reconciliation_interval = reconciliation_interval
        self._orders: dict[str, ExecutionOrder] = {}
        self._decision_ids: dict[str, str] = {}
        self._positions: tuple[BrokerPosition, ...] = ()
        self._lock = threading.RLock()
        self._kill_switch_active = False
        self._stop_reconciliation = threading.Event()
        self._reconciliation_thread: threading.Thread | None = None
        self._last_reconciliation_error: str | None = None
        self._reconciliation_halted = False
        self._reconciliation_halt_reason: str | None = None
        self._last_reconciliation_reset: tuple[str, str] | None = None
        if conduct_guard is None:
            from services.execution.execution_slicer import ConductSurveillanceGuard

            conduct_guard = ConductSurveillanceGuard()
        required_guard_methods = (
            "register_order",
            "record_fill",
            "authorize_cancel",
            "record_cancel",
            "cancel_failed",
        )
        if any(
            not callable(getattr(conduct_guard, name, None))
            for name in required_guard_methods
        ):
            raise TypeError("conduct_guard must implement the surveillance guard interface")
        self.conduct_guard = conduct_guard
        self._kill_switch_reason: str | None = None
        if auto_reconcile:
            self.start_reconciliation()

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_active

    @property
    def kill_switch_reason(self) -> str | None:
        return self._kill_switch_reason

    @property
    def last_reconciliation_error(self) -> str | None:
        return self._last_reconciliation_error

    @property
    def reconciliation_halted(self) -> bool:
        with self._lock:
            return self._reconciliation_halted

    @property
    def reconciliation_halt_reason(self) -> str | None:
        with self._lock:
            return self._reconciliation_halt_reason

    @property
    def last_reconciliation_reset(self) -> tuple[str, str] | None:
        with self._lock:
            return self._last_reconciliation_reset

    @property
    def orders(self) -> tuple[ExecutionOrder, ...]:
        with self._lock:
            return tuple(self._orders.values())

    @property
    def positions(self) -> tuple[BrokerPosition, ...]:
        with self._lock:
            return self._positions

    @property
    def worst_case_positions(self) -> tuple[BrokerPosition, ...]:
        """Return broker positions plus full-size exposure for UNKNOWN orders."""
        with self._lock:
            unknown = tuple(
                BrokerPosition(order.symbol, order.side, order.units)
                for order in self._orders.values()
                if order.state is OrderState.UNKNOWN
            )
            return self._positions + unknown

    @property
    def worst_case_exposure_units(self) -> dict[str, float]:
        """Gross exposure by symbol, counting each UNKNOWN order as fully filled."""
        with self._lock:
            exposure: dict[str, float] = {}
            for position in self._positions:
                exposure[position.symbol] = (
                    exposure.get(position.symbol, 0.0) + position.units
                )
            for order in self._orders.values():
                if order.state is OrderState.UNKNOWN:
                    exposure[order.symbol] = (
                        exposure.get(order.symbol, 0.0) + order.units
                    )
            return exposure

    def submit(
        self,
        approval: RiskApproval | None,
        *,
        now=None,
    ) -> ExecutionOrder:
        """Validate approval, derive idempotent ID, and submit once."""
        if not self.risk_gate.verify_approval(approval, now=now):
            raise InvalidApprovalError("A valid, unexpired A4 approval is required")
        assert approval is not None
        with self._lock:
            if self._kill_switch_active:
                raise InvalidApprovalError("Global kill switch is active")
            if self._reconciliation_halted:
                raise ReconciliationHaltedError(
                    "OMS reconciliation is halted: "
                    f"{self._reconciliation_halt_reason or 'operator reset required'}"
                )
            if approval.decision_id in self._decision_ids:
                raise DuplicateDecisionError(
                    f"Decision {approval.decision_id!r} has already been submitted"
                )
            reconciliation = self.reconcile_once()
            if reconciliation.divergences:
                raise ReconciliationHaltedError(
                    "OMS reconciliation is halted: "
                    + "; ".join(reconciliation.divergences)
                )
            order_id = self.order_id_for_decision(approval.decision_id)
            try:
                broker_order = self.broker.place_order(order_id, approval)
                if broker_order.state is OrderState.UNKNOWN:
                    raise BrokerSubmissionUnknownError(
                        "Broker acknowledged submission with an UNKNOWN order state"
                    )
            except BrokerRequestRejectedError:
                self._decision_ids[approval.decision_id] = order_id
                self._orders[order_id] = self._execution_order_from_approval(
                    order_id,
                    approval,
                    OrderState.REJECTED,
                    filled_units=0.0,
                )
                raise
            except Exception as error:
                reason = (
                    f"order_submission_state_unknown: {type(error).__name__}: {error}"
                )
                self._latch_reconciliation_halt(reason)
                self._decision_ids[approval.decision_id] = order_id
                self._orders[order_id] = self._execution_order_from_approval(
                    order_id,
                    approval,
                    OrderState.UNKNOWN,
                    filled_units=approval.units,
                )
                self.conduct_guard.register_order(order_id)
                try:
                    self.reconcile_once()
                except Exception:
                    LOGGER.exception(
                        "Post-submit reconciliation failed for UNKNOWN order %s",
                        order_id,
                    )
                raise
            try:
                self._validate_broker_ack(order_id, approval, broker_order)
            except RuntimeError as error:
                self._latch_reconciliation_halt(
                    f"invalid_broker_acknowledgement: {error}"
                )
                try:
                    self.broker.cancel_order(broker_order.order_id)
                except Exception as cancel_error:
                    raise RuntimeError(
                        f"{error}; failed to cancel broker order "
                        f"{broker_order.order_id}: {cancel_error}"
                    ) from error
                raise
            order = self._to_execution_order(approval.decision_id, broker_order)
            self._decision_ids[approval.decision_id] = order_id
            self._orders[order_id] = order
            self.conduct_guard.register_order(order_id)
            if order.filled_units > 0:
                self.conduct_guard.record_fill(order_id, order.filled_units)
            try:
                self._positions = self.broker.list_positions()
            except Exception as error:
                self._latch_reconciliation_halt(
                    f"position_snapshot_failed_after_submit: {type(error).__name__}: {error}"
                )
                raise
            return order

    def cancel_order(self, order_id: str, *, now: float | None = None) -> None:
        """Cancel an order only after conduct checks authorize the request."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                raise KeyError(f"Unknown order {order_id}")
            if order.state not in ACTIVE_ORDER_STATES:
                return
            self.conduct_guard.authorize_cancel(order_id, now=now)
            try:
                self.broker.cancel_order(order_id)
            except Exception:
                self.conduct_guard.cancel_failed(order_id)
                raise
            self.conduct_guard.record_cancel(order_id)
            self.reconcile_once()

    @staticmethod
    def order_id_for_decision(decision_id: str) -> str:
        if not isinstance(decision_id, str) or not decision_id.strip():
            raise ValueError("decision_id must be non-empty")
        digest = hashlib.sha256(decision_id.encode("utf-8")).hexdigest()
        return f"k-{digest[:32]}"

    def reconcile_once(self) -> ReconciliationResult:
        """Synchronize against broker truth and latch on any divergence or error."""
        try:
            with self._lock:
                broker_positions = self.broker.list_positions()
                broker_order_list = self.broker.list_orders()
                broker_orders = {order.order_id: order for order in broker_order_list}
                if len(broker_orders) != len(broker_order_list):
                    raise RuntimeError("Broker returned duplicate order identifiers")
                local_before = self._positions
                expected_position_units = self._signed_position_units(local_before)
                updates = []
                divergences = []
                for order_id, local_order in tuple(self._orders.items()):
                    broker_order = broker_orders.get(order_id)
                    if broker_order is None:
                        divergences.append(f"local_order_missing_at_broker:{order_id}")
                        continue
                    if not isinstance(broker_order.state, OrderState):
                        raise RuntimeError(
                            f"Unknown broker order state for {order_id}: "
                            f"{broker_order.state!r}"
                        )
                    if (
                        not isinstance(broker_order.decision_id, str)
                        or not broker_order.decision_id.strip()
                        or order_id != self.order_id_for_decision(broker_order.decision_id)
                    ):
                        divergences.append(f"unknown_broker_order:{order_id}")
                        broker_order = self._as_unknown_broker_order(
                            broker_order,
                            order_id,
                        )
                    if broker_order.state is OrderState.UNKNOWN:
                        divergences.append(f"unknown_order_state:{order_id}")
                    updated = self._to_execution_order(
                        broker_order.decision_id,
                        broker_order,
                    )
                    immutable_local = (
                        local_order.decision_id,
                        local_order.symbol,
                        local_order.side,
                        local_order.units,
                        local_order.entry_price,
                        local_order.stop_loss,
                        local_order.take_profit,
                    )
                    immutable_broker = (
                        updated.decision_id,
                        updated.symbol,
                        updated.side,
                        updated.units,
                        updated.entry_price,
                        updated.stop_loss,
                        updated.take_profit,
                    )
                    if immutable_local != immutable_broker:
                        divergences.append(f"local_order_fields_changed:{order_id}")
                    if not self._valid_state_transition(
                        local_order.state,
                        updated.state,
                    ):
                        divergences.append(f"local_order_state_diverged:{order_id}")
                    if updated.filled_units > local_order.filled_units:
                        self._add_position_fill(
                            expected_position_units,
                            updated.side,
                            updated.symbol,
                            updated.filled_units - local_order.filled_units,
                        )
                        self.conduct_guard.record_fill(
                            order_id,
                            updated.filled_units - local_order.filled_units,
                        )
                    elif updated.filled_units < local_order.filled_units and not math.isclose(
                        updated.filled_units,
                        local_order.filled_units,
                        rel_tol=1e-12,
                    ):
                        divergences.append(
                            f"local_order_fill_quantity_regressed:{order_id}"
                        )
                    if updated != local_order:
                        self._orders[order_id] = updated
                        updates.append(order_id)
                for order_id, broker_order in broker_orders.items():
                    if not isinstance(broker_order.state, OrderState):
                        raise RuntimeError(
                            f"Unknown broker order state for {order_id}: "
                            f"{broker_order.state!r}"
                        )
                    if broker_order.state is OrderState.UNKNOWN:
                        divergences.append(f"unknown_order_state:{order_id}")
                    if order_id in self._orders:
                        continue
                    if (
                        not isinstance(broker_order.decision_id, str)
                        or not broker_order.decision_id.strip()
                        or order_id != self.order_id_for_decision(broker_order.decision_id)
                    ):
                        divergences.append(f"unknown_broker_order:{order_id}")
                        broker_order = self._as_unknown_broker_order(
                            broker_order,
                            order_id,
                        )
                        self._orders[order_id] = self._to_execution_order(
                            broker_order.decision_id,
                            broker_order,
                        )
                        self._decision_ids[broker_order.decision_id] = order_id
                        self.conduct_guard.register_order(order_id)
                        self.conduct_guard.record_fill(
                            order_id,
                            broker_order.units,
                        )
                        updates.append(order_id)
                        continue
                    tracked_order = self._to_execution_order(
                        broker_order.decision_id,
                        broker_order,
                    )
                    self._add_position_fill(
                        expected_position_units,
                        tracked_order.side,
                        tracked_order.symbol,
                        tracked_order.filled_units,
                    )
                    self._orders[order_id] = tracked_order
                    self._decision_ids[broker_order.decision_id] = order_id
                    self.conduct_guard.register_order(order_id)
                    if tracked_order.filled_units > 0:
                        self.conduct_guard.record_fill(
                            order_id,
                            tracked_order.filled_units,
                        )
                    updates.append(order_id)

                expected_positions = self._positions_from_signed_units(
                    expected_position_units
                )
                expected_signed = self._signed_position_units(expected_positions)
                broker_signed = self._signed_position_units(broker_positions)
                symbols = set(expected_signed) | set(broker_signed)
                positions_match = all(
                    math.isclose(
                        expected_signed.get(symbol, 0.0),
                        broker_signed.get(symbol, 0.0),
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                    for symbol in symbols
                ) and not any(
                    order.state is OrderState.UNKNOWN
                    for order in self._orders.values()
                )
                if not positions_match:
                    divergences.append("position_snapshot_mismatch")
                if divergences:
                    self._latch_reconciliation_halt("; ".join(divergences))
                else:
                    self._last_reconciliation_error = None
                result = ReconciliationResult(
                    positions_match=positions_match,
                    local_positions=expected_positions,
                    broker_positions=broker_positions,
                    updated_order_ids=tuple(updates),
                    orders_match=not divergences or not any(
                        item.startswith(
                            (
                                "local_order_",
                                "unknown_broker_order",
                                "unknown_order_state",
                            )
                        )
                        for item in divergences
                    ),
                    divergences=tuple(divergences),
                )
                self._positions = broker_positions
                return result
        except Exception as error:
            with self._lock:
                reason = f"reconciliation_exception: {type(error).__name__}: {error}"
                self._latch_reconciliation_halt(reason)
                self._last_reconciliation_error = reason
            raise

    def reset_reconciliation_halt(self, *, operator: str, reason: str) -> None:
        """Clear the latch only after an operator-requested clean reconciliation."""
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError("operator must identify the manual reset operator")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must explain the manual reset")
        with self._lock:
            result = self.reconcile_once()
            if (
                not result.positions_match
                or not result.orders_match
                or result.divergences
            ):
                raise RuntimeError(
                    "Cannot clear reconciliation halt while broker state is divergent: "
                    + "; ".join(result.divergences)
                )
            self._reconciliation_halted = False
            self._reconciliation_halt_reason = None
            self._last_reconciliation_error = None
            self._last_reconciliation_reset = (operator.strip(), reason.strip())

    def flatten_position(self, position: BrokerPosition) -> None:
        """Flatten through the OMS and refresh its position snapshot."""
        with self._lock:
            try:
                self.broker.flatten_position(position)
                self._positions = self.broker.list_positions()
            except Exception as error:
                reason = f"position_flatten_failed: {type(error).__name__}: {error}"
                self._latch_reconciliation_halt(reason)
                self._last_reconciliation_error = reason
                raise

    def apply_replay_exit_fill(
        self,
        *,
        symbol: str,
        side: str,
        units: float,
    ) -> None:
        """Apply a simulated exit fill through the replay-only mock broker."""
        if not isinstance(self.broker, MockBroker):
            raise TypeError("Replay exit fills require MockBroker")
        with self._lock:
            try:
                self.broker.apply_exit_fill(symbol, side, units)
                self._positions = self.broker.list_positions()
            except Exception as error:
                reason = f"position_exit_failed: {type(error).__name__}: {error}"
                self._latch_reconciliation_halt(reason)
                self._last_reconciliation_error = reason
                raise

    def start_reconciliation(self) -> None:
        """Start periodic reconciliation; errors remain observable on the OMS."""
        with self._lock:
            if self._reconciliation_thread and self._reconciliation_thread.is_alive():
                return
            self._stop_reconciliation.clear()
            self._reconciliation_thread = threading.Thread(
                target=self._reconciliation_loop,
                name="kronos-oms-reconciliation",
                daemon=True,
            )
            self._reconciliation_thread.start()

    def stop_reconciliation(self, *, timeout: float | None = None) -> None:
        self._stop_reconciliation.set()
        thread = self._reconciliation_thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                raise TimeoutError("Reconciliation thread did not stop in time")

    def global_kill_switch(
        self,
        *,
        reason: str = "operator_requested",
    ) -> KillSwitchResult:
        """Prevent future submissions, cancel open orders, then flatten positions."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be non-empty")
        with self._lock:
            self._kill_switch_active = True
            self._kill_switch_reason = reason.strip()
        failures = []
        canceled = []
        flattened = []
        for order in self.broker.list_orders():
            if order.state not in ACTIVE_ORDER_STATES:
                continue
            try:
                self.broker.cancel_order(order.order_id)
                canceled.append(order.order_id)
            except Exception as error:
                failures.append(f"cancel {order.order_id}: {error}")
        for position in self.broker.list_positions():
            try:
                self.broker.flatten_position(position)
                flattened.append(position)
            except Exception as error:
                failures.append(f"flatten {position.symbol}: {error}")
        self.reconcile_once()
        if failures:
            raise KillSwitchExecutionError("; ".join(failures))
        return KillSwitchResult(tuple(canceled), tuple(flattened))

    def shutdown(self, *, timeout: float | None = None) -> None:
        """Stop background reconciliation without affecting broker positions."""
        self.stop_reconciliation(timeout=timeout)

    def _reconciliation_loop(self) -> None:
        while not self._stop_reconciliation.wait(self.reconciliation_interval):
            try:
                self.reconcile_once()
            except Exception:
                LOGGER.exception("OMS reconciliation failed; submissions remain halted")

    def _latch_reconciliation_halt(self, reason: str) -> None:
        self._reconciliation_halted = True
        if self._reconciliation_halt_reason is None:
            self._reconciliation_halt_reason = reason
        self._last_reconciliation_error = reason

    @staticmethod
    def _execution_order_from_approval(
        order_id: str,
        approval: RiskApproval,
        state: OrderState,
        *,
        filled_units: float,
    ) -> ExecutionOrder:
        return ExecutionOrder(
            order_id=order_id,
            decision_id=approval.decision_id,
            symbol=approval.symbol,
            side=approval.side,
            units=approval.units,
            filled_units=filled_units,
            entry_price=approval.entry_price,
            stop_loss=approval.stop,
            take_profit=approval.target,
            max_slippage=approval.max_slippage,
            state=state,
            server_side_protection=False,
            average_fill_price=(
                approval.entry_price if state is OrderState.UNKNOWN else None
            ),
        )

    @staticmethod
    def _as_unknown_broker_order(
        broker_order: BrokerOrder,
        order_id: str,
    ) -> BrokerOrder:
        return replace(
            broker_order,
            decision_id=(
                broker_order.decision_id
                if isinstance(broker_order.decision_id, str)
                and broker_order.decision_id.strip()
                else f"unmapped:{order_id}"
            ),
            state=OrderState.UNKNOWN,
            filled_units=broker_order.units,
            average_fill_price=(
                broker_order.average_fill_price or broker_order.entry_price
            ),
        )

    @staticmethod
    def _signed_position_units(
        positions: Iterable[BrokerPosition],
    ) -> dict[str, float]:
        signed_units: dict[str, float] = {}
        for position in positions:
            if (
                not isinstance(position.units, (int, float))
                or not math.isfinite(position.units)
                or position.units < 0
                or position.side not in {"long", "short"}
            ):
                raise ValueError(f"Invalid broker position for {position.symbol}")
            units = position.units if position.side == "long" else -position.units
            signed_units[position.symbol] = signed_units.get(position.symbol, 0.0) + units
        return signed_units

    @staticmethod
    def _add_position_fill(
        positions: dict[str, float],
        side: str,
        symbol: str,
        units: float,
    ) -> None:
        positions[symbol] = positions.get(symbol, 0.0) + (
            units if side == "long" else -units
        )

    @staticmethod
    def _positions_from_signed_units(
        positions: dict[str, float],
    ) -> tuple[BrokerPosition, ...]:
        return tuple(
            BrokerPosition(
                symbol=symbol,
                side="long" if units > 0 else "short",
                units=abs(units),
            )
            for symbol, units in sorted(positions.items())
            if not math.isclose(units, 0.0, abs_tol=1e-12)
        )

    @staticmethod
    def _valid_state_transition(previous: OrderState, current: OrderState) -> bool:
        allowed = {
            OrderState.PENDING: {
                OrderState.PENDING,
                OrderState.NEW,
                OrderState.PARTIAL,
                OrderState.FILLED,
                OrderState.CANCELED,
                OrderState.REJECTED,
                OrderState.UNKNOWN,
            },
            OrderState.NEW: {
                OrderState.NEW,
                OrderState.PARTIAL,
                OrderState.FILLED,
                OrderState.CANCELED,
                OrderState.REJECTED,
                OrderState.UNKNOWN,
            },
            OrderState.PARTIAL: {
                OrderState.PARTIAL,
                OrderState.FILLED,
                OrderState.CANCELED,
                OrderState.UNKNOWN,
            },
            OrderState.FILLED: {OrderState.FILLED, OrderState.UNKNOWN},
            OrderState.CANCELED: {OrderState.CANCELED, OrderState.UNKNOWN},
            OrderState.REJECTED: {OrderState.REJECTED, OrderState.UNKNOWN},
            OrderState.UNKNOWN: set(OrderState),
        }
        return current in allowed[previous]

    @staticmethod
    def _validate_broker_ack(
        order_id: str,
        approval: RiskApproval,
        broker_order: BrokerOrder,
    ) -> None:
        if not isinstance(broker_order.state, OrderState):
            raise RuntimeError(
                f"Broker returned an unknown order state: {broker_order.state!r}"
            )
        if broker_order.state in {OrderState.CANCELED, OrderState.REJECTED}:
            raise BrokerRequestRejectedError(
                f"Broker did not accept the submitted order: {broker_order.state.value}"
            )
        expected = (
            order_id,
            approval.decision_id,
            approval.symbol,
            approval.side,
            approval.units,
            approval.entry_price,
            approval.stop,
            approval.target,
            approval.max_slippage,
        )
        actual = (
            broker_order.order_id,
            broker_order.decision_id,
            broker_order.symbol,
            broker_order.side,
            broker_order.units,
            broker_order.entry_price,
            broker_order.stop_loss,
            broker_order.take_profit,
            broker_order.max_slippage,
        )
        if actual != expected:
            raise RuntimeError("Broker acknowledgement differs from signed approval")
        if not broker_order.server_side_protection:
            raise RuntimeError("Broker did not confirm server-side stop and target")

    @staticmethod
    def _to_execution_order(
        decision_id: str,
        broker_order: BrokerOrder,
    ) -> ExecutionOrder:
        return ExecutionOrder(
            order_id=broker_order.order_id,
            decision_id=decision_id,
            symbol=broker_order.symbol,
            side=broker_order.side,
            units=broker_order.units,
            filled_units=(
                broker_order.units
                if broker_order.state is OrderState.UNKNOWN
                else broker_order.filled_units
            ),
            entry_price=broker_order.entry_price,
            stop_loss=broker_order.stop_loss,
            take_profit=broker_order.take_profit,
            max_slippage=broker_order.max_slippage,
            state=broker_order.state,
            server_side_protection=broker_order.server_side_protection,
            average_fill_price=(
                broker_order.entry_price
                if broker_order.state is OrderState.UNKNOWN
                else broker_order.average_fill_price
            ),
        )


__all__ = [
    "BrokerAdapter",
    "BrokerOrder",
    "BrokerPosition",
    "BrokerRequestRejectedError",
    "BrokerSubmissionUnknownError",
    "DuplicateDecisionError",
    "ExecutionOrder",
    "InvalidApprovalError",
    "KillSwitchExecutionError",
    "KillSwitchResult",
    "MockBroker",
    "OrderManagementSystem",
    "OrderState",
    "ReconciliationHaltedError",
    "ReconciliationResult",
]
