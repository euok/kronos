"""Approval-gated execution, mock brokerage, and order reconciliation."""

from __future__ import annotations

import hashlib
import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable

from services.risk.risk_gate import RiskApproval, RiskGate


class OrderState(str, Enum):
    PENDING = "Pending"
    NEW = "New"
    PARTIAL = "Partial"
    FILLED = "Filled"
    CANCELED = "Canceled"
    REJECTED = "Rejected"


ACTIVE_ORDER_STATES = frozenset(
    {OrderState.PENDING, OrderState.NEW, OrderState.PARTIAL}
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


class OrderManagementSystem:
    """Submit only signed risk approvals and reconcile against broker truth."""

    def __init__(
        self,
        risk_gate: RiskGate,
        broker: BrokerAdapter,
        *,
        reconciliation_interval: float = 5.0,
        auto_reconcile: bool = True,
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
        if auto_reconcile:
            self.start_reconciliation()

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_active

    @property
    def last_reconciliation_error(self) -> str | None:
        return self._last_reconciliation_error

    @property
    def orders(self) -> tuple[ExecutionOrder, ...]:
        with self._lock:
            return tuple(self._orders.values())

    @property
    def positions(self) -> tuple[BrokerPosition, ...]:
        with self._lock:
            return self._positions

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
            if approval.decision_id in self._decision_ids:
                raise DuplicateDecisionError(
                    f"Decision {approval.decision_id!r} has already been submitted"
                )
            order_id = self.order_id_for_decision(approval.decision_id)
            broker_order = self.broker.place_order(order_id, approval)
            try:
                self._validate_broker_ack(order_id, approval, broker_order)
            except RuntimeError as error:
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
            return order

    @staticmethod
    def order_id_for_decision(decision_id: str) -> str:
        if not isinstance(decision_id, str) or not decision_id.strip():
            raise ValueError("decision_id must be non-empty")
        digest = hashlib.sha256(decision_id.encode("utf-8")).hexdigest()
        return f"kronos-{digest[:32]}"

    def reconcile_once(self) -> ReconciliationResult:
        """Synchronize local order/position state and report position divergence."""
        broker_orders = {order.order_id: order for order in self.broker.list_orders()}
        broker_positions = self.broker.list_positions()
        with self._lock:
            local_before = self._positions
            updates = []
            for order_id, local_order in tuple(self._orders.items()):
                broker_order = broker_orders.get(order_id)
                if broker_order is None:
                    continue
                updated = self._to_execution_order(
                    broker_order.decision_id,
                    broker_order,
                )
                if updated != local_order:
                    self._orders[order_id] = updated
                    updates.append(order_id)
            for order_id, broker_order in broker_orders.items():
                if (
                    order_id in self._orders
                    or not isinstance(broker_order.decision_id, str)
                    or not broker_order.decision_id.strip()
                    or order_id != self.order_id_for_decision(broker_order.decision_id)
                ):
                    continue
                self._orders[order_id] = self._to_execution_order(
                    broker_order.decision_id,
                    broker_order,
                )
                self._decision_ids[broker_order.decision_id] = order_id
                updates.append(order_id)
            positions_match = self._position_key(local_before) == self._position_key(
                broker_positions
            )
            result = ReconciliationResult(
                positions_match=positions_match,
                local_positions=local_before,
                broker_positions=broker_positions,
                updated_order_ids=tuple(updates),
            )
            self._positions = broker_positions
            self._last_reconciliation_error = None
            return result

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

    def global_kill_switch(self) -> KillSwitchResult:
        """Prevent future submissions, cancel open orders, then flatten positions."""
        with self._lock:
            self._kill_switch_active = True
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
            except Exception as error:
                self._last_reconciliation_error = f"{type(error).__name__}: {error}"

    @staticmethod
    def _position_key(positions: Iterable[BrokerPosition]) -> tuple[tuple[str, str, float], ...]:
        return tuple(sorted((p.symbol, p.side, p.units) for p in positions))

    @staticmethod
    def _validate_broker_ack(
        order_id: str,
        approval: RiskApproval,
        broker_order: BrokerOrder,
    ) -> None:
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
            filled_units=broker_order.filled_units,
            entry_price=broker_order.entry_price,
            stop_loss=broker_order.stop_loss,
            take_profit=broker_order.take_profit,
            max_slippage=broker_order.max_slippage,
            state=broker_order.state,
            server_side_protection=broker_order.server_side_protection,
            average_fill_price=broker_order.average_fill_price,
        )


__all__ = [
    "BrokerAdapter",
    "BrokerOrder",
    "BrokerPosition",
    "DuplicateDecisionError",
    "ExecutionOrder",
    "InvalidApprovalError",
    "KillSwitchExecutionError",
    "KillSwitchResult",
    "MockBroker",
    "OrderManagementSystem",
    "OrderState",
    "ReconciliationResult",
]
