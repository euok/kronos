"""Paper-only operator controls scoped to replay-owned services."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid
from typing import Any

from services.audit.audit_service import AuditService
from services.execution.oms import (
    BrokerPosition,
    OrderManagementSystem,
    ReconciliationResult,
)
from services.risk.risk_gate import RiskLimits, compute_limits_digest

from .models import (
    KillSwitchResponse,
    ReconciliationOrder,
    ReconciliationPosition,
    ReconciliationResponse,
    RiskLimitConfirmResponse,
    RiskLimitProposalResponse,
    RiskLimitValues,
    RiskLimitsResponse,
    RiskTelemetry,
    RiskTelemetryPoint,
)
from .replay import _replay_risk_limits


CONTROL_RUN_ID = "console-control-plane"
PROPOSAL_TTL = timedelta(minutes=5)


@dataclass(frozen=True)
class _LimitProposal:
    proposal_id: str
    limits: RiskLimits
    digest: str
    base_digest: str
    expires_at: datetime


class ConsoleControlPlane:
    """Own mutable paper-console risk settings and active replay OMS handles."""

    def __init__(
        self,
        *,
        state_path: str | Path,
        audit_path: str | Path,
        kill_switch_path: str | Path,
    ) -> None:
        self.state_path = Path(state_path)
        self.audit_path = Path(audit_path)
        self.kill_switch_path = Path(kill_switch_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit = AuditService(self.audit_path)
        self.lock = threading.RLock()
        self._active_oms: dict[str, OrderManagementSystem] = {}
        self._last_reconciliation: dict[str, datetime] = {}
        self._proposals: dict[str, _LimitProposal] = {}
        self._kill_switch_armed = self.kill_switch_path.exists()
        self._telemetry: dict[str, Any] = {}
        self._telemetry_history: list[RiskTelemetryPoint] = []
        self._limits, self._limits_updated_at = self._load_limits()

    @property
    def kill_switch_armed(self) -> bool:
        with self.lock:
            return self._kill_switch_armed

    @property
    def limits(self) -> RiskLimits:
        with self.lock:
            return self._limits

    @property
    def limits_digest(self) -> str:
        with self.lock:
            return compute_limits_digest(self._limits)

    def risk_limits_response(self, active_jobs: int) -> RiskLimitsResponse:
        now = datetime.now(timezone.utc)
        with self.lock:
            active = bool(self._active_oms)
            telemetry = dict(self._telemetry)
            telemetry_response = RiskTelemetry(
                available=active and bool(telemetry),
                active=active,
                updated_at=telemetry.get("updated_at"),
                equity=telemetry.get("equity") if active else None,
                daily_pnl=telemetry.get("daily_pnl") if active else None,
                peak_equity=telemetry.get("peak_equity") if active else None,
                drawdown_pct=telemetry.get("drawdown_pct") if active else None,
                drawdown_tier=telemetry.get("drawdown_tier") if active else None,
                portfolio_var=telemetry.get("portfolio_var") if active else None,
                portfolio_es=telemetry.get("portfolio_es") if active else None,
                exposure_units=telemetry.get("exposure_units", {}) if active else {},
                orders_last_minute=telemetry.get("orders_last_minute") if active else None,
                blackout_active=telemetry.get("blackout_active") if active else None,
                not_instrumented=(
                    []
                    if active
                    else [
                        "portfolio telemetry is available only while an isolated replay OMS is active",
                        "blackout calendar is not configured in the paper console",
                    ]
                ),
            )
            return RiskLimitsResponse(
                limits=RiskLimitValues.model_validate(asdict(self._limits)),
                limits_digest=compute_limits_digest(self._limits),
                updated_at=self._limits_updated_at,
                active_jobs=active_jobs,
                kill_switch_armed=self._kill_switch_armed,
                telemetry=telemetry_response,
                telemetry_history=(
                    list(self._telemetry_history) if active else []
                ),
            )

    def propose_limits(
        self,
        limits: RiskLimits,
        *,
        expected_digest: str,
        active_jobs: int,
    ) -> RiskLimitProposalResponse:
        with self.lock:
            self._assert_limits_change_allowed(expected_digest, active_jobs)
            proposal_id = uuid.uuid4().hex
            expires_at = datetime.now(timezone.utc) + PROPOSAL_TTL
            digest = compute_limits_digest(limits)
            proposal = _LimitProposal(
                proposal_id=proposal_id,
                limits=limits,
                digest=digest,
                base_digest=compute_limits_digest(self._limits),
                expires_at=expires_at,
            )
            self._proposals[proposal_id] = proposal
            self.audit.record(
                "A6",
                "risk_limits_proposed",
                {
                    "proposal_id": proposal_id,
                    "base_limits_digest": proposal.base_digest,
                    "proposed_limits_digest": digest,
                    "limits": asdict(limits),
                    "expires_at": expires_at.isoformat(),
                },
                run_id=CONTROL_RUN_ID,
            )
            return RiskLimitProposalResponse(
                proposal_id=proposal_id,
                limits_digest=digest,
                expires_at=expires_at,
                status="proposed",
            )

    def confirm_limits(
        self,
        proposal_id: str,
        *,
        reason: str,
        active_jobs: int,
    ) -> RiskLimitConfirmResponse:
        with self.lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None:
                raise ValueError("Risk limit proposal is unknown or already consumed")
            if datetime.now(timezone.utc) >= proposal.expires_at:
                self._proposals.pop(proposal_id, None)
                raise ValueError("Risk limit proposal has expired")
            if proposal.base_digest != compute_limits_digest(self._limits):
                self._proposals.pop(proposal_id, None)
                raise ValueError("Risk limits changed after this proposal was created")
            self._assert_limits_change_allowed(proposal.base_digest, active_jobs)
            self._persist_limits(proposal.limits)
            self._limits = proposal.limits
            self._limits_updated_at = datetime.now(timezone.utc)
            self._proposals.pop(proposal_id, None)
            event = self.audit.record(
                "A6",
                "risk_limits_confirmed",
                {
                    "proposal_id": proposal_id,
                    "limits_digest": proposal.digest,
                    "reason": reason.strip(),
                    "limits": asdict(proposal.limits),
                },
                run_id=CONTROL_RUN_ID,
            )
            return RiskLimitConfirmResponse(
                limits=RiskLimitValues.model_validate(asdict(self._limits)),
                limits_digest=proposal.digest,
                updated_at=self._limits_updated_at,
                audit_event_id=event.event_hash,
                status="confirmed",
            )

    def register_oms(self, run_id: str, oms: OrderManagementSystem) -> None:
        with self.lock:
            if run_id in self._active_oms:
                raise RuntimeError(f"OMS already registered for run {run_id}")
            self._active_oms[run_id] = oms
            self._telemetry = {}
            self._telemetry_history = []
            if self._kill_switch_armed:
                try:
                    oms.global_kill_switch(reason="operator_kill_switch")
                except Exception:
                    self._active_oms.pop(run_id, None)
                    raise

    def unregister_oms(self, run_id: str) -> None:
        with self.lock:
            self._active_oms.pop(run_id, None)
            self._last_reconciliation.pop(run_id, None)
            self._telemetry = {}
            self._telemetry_history = []

    def update_telemetry(self, run_id: str, values: dict[str, Any]) -> None:
        with self.lock:
            if run_id not in self._active_oms:
                return
            self._telemetry = dict(values)
            updated_at = datetime.now(timezone.utc)
            self._telemetry["updated_at"] = updated_at
            if values.get("portfolio_var") is not None or values.get("portfolio_es") is not None:
                self._telemetry_history.append(
                    RiskTelemetryPoint(
                        timestamp=updated_at,
                        portfolio_var=values.get("portfolio_var"),
                        portfolio_es=values.get("portfolio_es"),
                    )
                )
                self._telemetry_history = self._telemetry_history[-500:]

    def should_stop_replay(self) -> bool:
        return self.kill_switch_armed

    def arm_kill_switch(self, reason: str) -> KillSwitchResponse:
        with self.lock:
            if not self._kill_switch_armed:
                self._write_kill_flag()
                self._kill_switch_armed = True
            active = tuple(self._active_oms.items())
            canceled: list[str] = []
            flattened: list[ReconciliationPosition] = []
            errors: list[str] = []
            for run_id, oms in active:
                try:
                    result = oms.global_kill_switch(reason=reason)
                    canceled.extend(result.canceled_order_ids)
                    flattened.extend(
                        ReconciliationPosition(
                            symbol=position.symbol,
                            side=position.side,
                            units=position.units,
                        )
                        for position in result.flattened_positions
                    )
                except Exception as error:
                    errors.append(f"{run_id}: {type(error).__name__}: {error}")
            event = self.audit.record(
                "A6",
                "kill_switch_armed",
                {
                    "reason": reason.strip(),
                    "canceled_order_ids": canceled,
                    "flattened_positions": [
                        item.model_dump() for item in flattened
                    ],
                    "active_oms_count": len(active),
                    "errors": errors,
                },
                run_id=CONTROL_RUN_ID,
            )
            return KillSwitchResponse(
                armed=True,
                canceled_order_ids=canceled,
                flattened_positions=flattened,
                active_oms_count=len(active),
                audit_event_id=event.event_hash,
                errors=errors,
                updated_at=event.timestamp,
            )

    def reconciliation_response(self) -> ReconciliationResponse:
        now = datetime.now(timezone.utc)
        with self.lock:
            oms_items = tuple(self._active_oms.items())
        if not oms_items:
            return ReconciliationResponse(
                status="not_configured",
                available=False,
                updated_at=now,
            )

        local_positions: list[ReconciliationPosition] = []
        broker_positions: list[ReconciliationPosition] = []
        local_orders: list[ReconciliationOrder] = []
        broker_orders: list[ReconciliationOrder] = []
        divergences: list[str] = []
        halted = False
        halt_reasons: list[str] = []
        failed = False
        for run_id, oms in oms_items:
            try:
                result: ReconciliationResult = oms.reconcile_once()
                self._last_reconciliation[run_id] = now
                local_positions.extend(self._position(item) for item in result.local_positions)
                broker_positions.extend(self._position(item) for item in result.broker_positions)
                local_orders.extend(self._local_orders(oms))
                broker_orders.extend(self._broker_orders(oms))
                divergences.extend(f"{run_id}:{item}" for item in result.divergences)
                halted = halted or oms.reconciliation_halted
                if oms.reconciliation_halt_reason:
                    halt_reasons.append(oms.reconciliation_halt_reason)
            except Exception as error:
                failed = True
                halted = True
                message = f"{run_id}:{type(error).__name__}:{error}"
                divergences.append(message)
                halt_reasons.append(message)

        state = (
            "error" if failed
            else "halted" if halted
            else "mismatch" if divergences
            else "clear"
        )
        return ReconciliationResponse(
            status=state,
            available=True,
            reconciliation_halted=halted,
            halt_reason="; ".join(halt_reasons) or None,
            last_reconciliation_at=now,
            local_positions=local_positions,
            broker_positions=broker_positions,
            local_orders=local_orders,
            broker_orders=broker_orders,
            divergences=divergences,
            updated_at=now,
        )

    def audit_paths(self) -> list[tuple[str, Path]]:
        return [("console", self.audit_path)]

    def _assert_limits_change_allowed(
        self,
        expected_digest: str,
        active_jobs: int,
    ) -> None:
        if self._kill_switch_armed:
            raise RuntimeError("Risk limits cannot change while the kill switch is armed")
        if active_jobs or self._active_oms:
            raise RuntimeError("Risk limits cannot change while a replay run is active")
        current_digest = compute_limits_digest(self._limits)
        if expected_digest != current_digest:
            raise ValueError("Risk limits changed; refresh and propose again")

    def _load_limits(self) -> tuple[RiskLimits, datetime]:
        if not self.state_path.exists():
            return _replay_risk_limits(), datetime.now(timezone.utc)
        try:
            with self.state_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            values = RiskLimitValues.model_validate(payload["limits"])
            limits = risk_limits_from_values(values)
            updated_at = datetime.fromisoformat(
                str(payload["updated_at"]).replace("Z", "+00:00")
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError("Persisted console risk limits are invalid") from error
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        return limits, updated_at.astimezone(timezone.utc)

    def _persist_limits(self, limits: RiskLimits) -> None:
        payload = {
            "limits": asdict(limits),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=".risk-limits.",
                suffix=".tmp",
                dir=self.state_path.parent,
                delete=False,
            ) as file:
                temporary = Path(file.name)
                json.dump(payload, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.state_path)
        except Exception:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _write_kill_flag(self) -> None:
        self.kill_switch_path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=".KILL_SWITCH.",
                suffix=".tmp",
                dir=self.kill_switch_path.parent,
                delete=False,
            ) as file:
                temporary = Path(file.name)
                file.write(datetime.now(timezone.utc).isoformat())
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.kill_switch_path)
        except Exception:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    @staticmethod
    def _position(position: BrokerPosition) -> ReconciliationPosition:
        return ReconciliationPosition(
            symbol=position.symbol,
            side=position.side,
            units=position.units,
        )

    @staticmethod
    def _local_orders(oms: OrderManagementSystem) -> list[ReconciliationOrder]:
        return [
            ReconciliationOrder(
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                units=order.units,
                filled_units=order.filled_units,
                state=order.state.value,
            )
            for order in oms.orders
        ]

    @staticmethod
    def _broker_orders(oms: OrderManagementSystem) -> list[ReconciliationOrder]:
        return [
            ReconciliationOrder(
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                units=order.units,
                filled_units=order.filled_units,
                state=order.state.value,
            )
            for order in oms.broker.list_orders()
        ]


def risk_limits_from_values(values: RiskLimitValues) -> RiskLimits:
    try:
        return RiskLimits(
            **{
                **values.model_dump(),
                "drawdown_tiers": tuple(tuple(tier) for tier in values.drawdown_tiers),
            }
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(str(error)) from error


def read_audit_records(path: Path) -> tuple[list[dict[str, Any]], str, str | None]:
    """Read parseable JSONL events even when a chain link is corrupt."""
    records: list[dict[str, Any]] = []
    try:
        audit = AuditService(path)
        records = [event.to_dict() for event in audit.events]
        return records, "intact", None
    except FileNotFoundError:
        return records, "unavailable", "Audit file is missing"
    except (OSError, TypeError, ValueError) as error:
        match = re.search(r"line (\d+)", str(error))
        broken_line = int(match.group(1)) if match else None
        try:
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        stored = json.loads(line)
                        payload = json.loads(stored.get("payload_json", "{}"))
                        if not isinstance(payload, dict):
                            raise ValueError("payload must be an object")
                        records.append({
                            "sequence": int(stored["sequence"]),
                            "timestamp": stored["timestamp"],
                            "run_id": stored["run_id"],
                            "decision_id": stored.get("decision_id"),
                            "component": stored["component"],
                            "event_type": stored["event_type"],
                            "latency_ms": stored.get("latency_ms"),
                            "previous_hash": stored["previous_hash"],
                            "event_hash": stored["event_hash"],
                            "payload": payload,
                            "_source_status": (
                                "broken"
                                if broken_line is None or line_number >= broken_line
                                else "intact"
                            ),
                        })
                    except (
                        AttributeError,
                        KeyError,
                        TypeError,
                        ValueError,
                        json.JSONDecodeError,
                    ):
                        continue
        except OSError as read_error:
            return records, "unavailable", str(read_error)
        if broken_line is not None:
            for record in records:
                if int(record["sequence"]) >= broken_line:
                    record["_source_status"] = "broken"
        return records, "broken", str(error)


@dataclass
class _AuditReadCacheEntry:
    signature: tuple[int, int, int, int, int]
    records: list[dict[str, Any]]
    chain_status: str
    error: str | None
    audit: AuditService | None


class AuditRecordCache:
    """Cache parsed audit records and incrementally verify append-only updates."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[Path, _AuditReadCacheEntry] = {}

    def read(self, path: Path) -> tuple[list[dict[str, Any]], str, str | None]:
        resolved_path = Path(path).resolve()
        try:
            stat = resolved_path.stat()
        except OSError:
            with self._lock:
                self._entries.pop(resolved_path, None)
            return read_audit_records(resolved_path)

        signature = self._signature(stat)
        with self._lock:
            cached = self._entries.get(resolved_path)
            if cached is not None and cached.signature == signature:
                return list(cached.records), cached.chain_status, cached.error

            if (
                cached is not None
                and cached.audit is not None
                and cached.signature[:2] == signature[:2]
                and signature[2] > cached.signature[2]
            ):
                existing_count = len(cached.records)
                try:
                    cached.audit.refresh()
                except (OSError, TypeError, ValueError):
                    records, chain_status, error = read_audit_records(resolved_path)
                    cached = _AuditReadCacheEntry(
                        signature=signature,
                        records=records,
                        chain_status=chain_status,
                        error=error,
                        audit=None,
                    )
                else:
                    cached.records.extend(
                        event.to_dict()
                        for event in cached.audit.events[existing_count:]
                    )
                    cached.signature = signature
                    return list(cached.records), "intact", None

            if cached is None or cached.signature != signature:
                try:
                    audit = AuditService(resolved_path)
                    records = [event.to_dict() for event in audit.events]
                    cached = _AuditReadCacheEntry(
                        signature=signature,
                        records=records,
                        chain_status="intact",
                        error=None,
                        audit=audit,
                    )
                except (OSError, TypeError, ValueError):
                    records, chain_status, error = read_audit_records(
                        resolved_path
                    )
                    cached = _AuditReadCacheEntry(
                        signature=signature,
                        records=records,
                        chain_status=chain_status,
                        error=error,
                        audit=None,
                    )

            self._entries[resolved_path] = cached
            return list(cached.records), cached.chain_status, cached.error

    @staticmethod
    def _signature(
        stat: os.stat_result,
    ) -> tuple[int, int, int, int, int]:
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )


def verify_audit_file(run_id: str, path: Path) -> dict[str, Any]:
    try:
        audit = AuditService(path)
    except FileNotFoundError:
        return {
            "run_id": run_id,
            "available": False,
            "verified": None,
            "error": "Audit file is missing",
        }
    except (OSError, ValueError) as error:
        match = re.search(r"line (\d+)", str(error))
        return {
            "run_id": run_id,
            "available": True,
            "verified": False,
            "first_broken_line": int(match.group(1)) if match else None,
            "error": str(error),
        }
    verified = audit.verify_chain()
    return {
        "run_id": run_id,
        "available": True,
        "verified": verified,
        "first_broken_line": None,
        "error": None if verified else "Audit hash chain verification failed",
    }


__all__ = [
    "CONTROL_RUN_ID",
    "AuditRecordCache",
    "ConsoleControlPlane",
    "read_audit_records",
    "risk_limits_from_values",
    "verify_audit_file",
]
