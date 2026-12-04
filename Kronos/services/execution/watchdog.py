"""Independent dead-man monitoring for OMS positions and active orders."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Callable

from services.audit.audit_service import AuditService
from services.execution.oms import ACTIVE_ORDER_STATES, OrderManagementSystem


LOGGER = logging.getLogger(__name__)


class DeadManWatchdog:
    """Run a dedicated heartbeat monitor that independently kills live risk."""

    def __init__(
        self,
        oms: OrderManagementSystem,
        audit_service: AuditService,
        *,
        check_interval_seconds: float = 1.0,
        timeout_seconds: float = 5.0,
        run_id: str | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        auto_start: bool = True,
    ) -> None:
        if not isinstance(oms, OrderManagementSystem):
            raise TypeError("oms must be an OrderManagementSystem")
        if not isinstance(audit_service, AuditService):
            raise TypeError("audit_service must be an AuditService")
        if not math.isfinite(check_interval_seconds) or check_interval_seconds <= 0:
            raise ValueError("check_interval_seconds must be finite and positive")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not callable(monotonic):
            raise TypeError("monotonic must be callable")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("run_id must be non-empty when supplied")
        self.oms = oms
        self.audit_service = audit_service
        self.check_interval_seconds = check_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.run_id = run_id.strip() if run_id else f"watchdog-{uuid.uuid4().hex}"
        self._monotonic = monotonic
        self._last_heartbeat_monotonic = monotonic()
        if not math.isfinite(self._last_heartbeat_monotonic):
            raise ValueError("monotonic clock must return a finite value")
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._fired = False
        self._last_error: str | None = None
        self._thread: threading.Thread | None = None
        if auto_start:
            self.start()

    @property
    def last_heartbeat_monotonic(self) -> float:
        with self._lock:
            return self._last_heartbeat_monotonic

    @property
    def fired(self) -> bool:
        with self._lock:
            return self._fired

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def heartbeat(self) -> None:
        timestamp = self._monotonic()
        if not math.isfinite(timestamp):
            raise ValueError("monotonic clock must return a finite value")
        with self._lock:
            if self._fired:
                raise RuntimeError("watchdog has fired and cannot be re-armed")
            self._last_heartbeat_monotonic = timestamp

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if self._fired:
                raise RuntimeError("watchdog has fired and cannot be restarted")
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._monitor_loop,
                name="kronos-dead-man-watchdog",
                daemon=True,
            )
            self._thread.start()

    def check_once(self) -> bool:
        """Check the heartbeat once; return true if the kill switch fired."""
        now = self._monotonic()
        if not math.isfinite(now):
            raise ValueError("monotonic clock must return a finite value")
        with self._lock:
            if self._fired:
                return True
            heartbeat_age = now - self._last_heartbeat_monotonic
            if heartbeat_age <= self.timeout_seconds:
                return False
            positions = getattr(
                self.oms,
                "worst_case_positions",
                self.oms.positions,
            )
            has_active_orders = any(
                order.state in ACTIVE_ORDER_STATES for order in self.oms.orders
            )
            if not positions and not has_active_orders:
                return False
            self._fired = True

        payload = {
            "reason": "dead_man_heartbeat_timeout",
            "heartbeat_age_seconds": heartbeat_age,
            "timeout_seconds": self.timeout_seconds,
        }
        try:
            result = self.oms.global_kill_switch(
                reason="dead_man_heartbeat_timeout"
            )
            payload.update(
                {
                    "canceled_order_ids": result.canceled_order_ids,
                    "flattened_positions": result.flattened_positions,
                }
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            with self._lock:
                self._last_error = message
            payload["kill_switch_error"] = message
            LOGGER.exception("Dead-man watchdog kill-switch execution failed")
        try:
            self.audit_service.record(
                "A6",
                "dead_man_watchdog_alert",
                payload,
                run_id=self.run_id,
                timestamp=datetime.now(timezone.utc),
            )
        except Exception as error:
            with self._lock:
                prior = self._last_error
                self._last_error = (
                    f"{prior}; audit failure: {error}" if prior else str(error)
                )
            LOGGER.exception("Failed to persist dead-man watchdog audit alert")
        return True

    def stop(self, *, timeout: float | None = None) -> None:
        if timeout is not None and (
            not math.isfinite(timeout) or timeout < 0
        ):
            raise ValueError("timeout must be finite and non-negative")
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                raise TimeoutError("Dead-man watchdog thread did not stop in time")

    def _monitor_loop(self) -> None:
        while not self._stop.wait(self.check_interval_seconds):
            try:
                self.check_once()
            except Exception:
                LOGGER.exception("Dead-man watchdog monitor iteration failed")


__all__ = ["DeadManWatchdog"]
