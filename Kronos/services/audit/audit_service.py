"""Append-only, hash-chained audit events for trading pipeline components."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


GENESIS_HASH = "0" * 64


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return {
            "index": [_jsonable(item) for item in value.index.tolist()],
            "columns": [str(column) for column in value.columns],
            "data": [
                [_jsonable(item) for item in row]
                for row in value.itertuples(index=False, name=None)
            ],
        }
    if isinstance(value, pd.Series):
        return {
            "index": [_jsonable(item) for item in value.index.tolist()],
            "name": value.name,
            "data": [_jsonable(item) for item in value.tolist()],
        }
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Audit payload cannot contain NaN or infinite numbers")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Audit payload contains unsupported value: {type(value).__name__}")


@dataclass(frozen=True)
class AuditEvent:
    sequence: int
    timestamp: datetime
    run_id: str
    decision_id: str | None
    component: str
    event_type: str
    payload_json: str
    latency_ms: float | None
    previous_hash: str
    event_hash: str

    @property
    def payload(self) -> dict[str, Any]:
        """Return a fresh decoded copy; stored event content remains immutable."""
        decoded = json.loads(self.payload_json)
        if not isinstance(decoded, dict):
            raise ValueError("Audit event payload must be a JSON object")
        return decoded

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "timestamp": self.timestamp.isoformat(),
            "run_id": self.run_id,
            "decision_id": self.decision_id,
            "component": self.component,
            "event_type": self.event_type,
            "payload": self.payload,
            "latency_ms": self.latency_ms,
            "previous_hash": self.previous_hash,
            "event_hash": self.event_hash,
        }


class AuditService:
    """Persist immutable audit records in memory and optionally append-only JSONL.

    Each record contains canonical JSON payload text and a SHA-256 chain link.
    Existing files are verified at startup before new events can be appended.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._events: list[AuditEvent] = []
        if self.path is not None:
            if self.path.exists():
                self._load_and_verify()
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.touch()

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def record(
        self,
        component: str,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        run_id: str,
        decision_id: str | None = None,
        timestamp: datetime | str | None = None,
        latency_ms: float | None = None,
    ) -> AuditEvent:
        if not component.strip() or not event_type.strip() or not run_id.strip():
            raise ValueError("component, event_type, and run_id must be non-empty")
        if decision_id is not None and not decision_id.strip():
            raise ValueError("decision_id must be non-empty when supplied")
        if latency_ms is not None and (
            not math.isfinite(latency_ms) or latency_ms < 0
        ):
            raise ValueError("latency_ms must be finite and non-negative")
        event_time = self._coerce_timestamp(timestamp)
        normalized = _jsonable(payload)
        if not isinstance(normalized, dict):
            raise TypeError("Audit payload must be a mapping")
        payload_json = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        with self._lock:
            previous_hash = self._events[-1].event_hash if self._events else GENESIS_HASH
            unsigned = {
                "sequence": len(self._events) + 1,
                "timestamp": event_time.isoformat(),
                "run_id": run_id,
                "decision_id": decision_id,
                "component": component,
                "event_type": event_type,
                "payload_json": payload_json,
                "latency_ms": latency_ms,
                "previous_hash": previous_hash,
            }
            event_hash = self._hash(unsigned)
            event = AuditEvent(
                sequence=unsigned["sequence"],
                timestamp=event_time,
                run_id=run_id,
                decision_id=decision_id,
                component=component,
                event_type=event_type,
                payload_json=payload_json,
                latency_ms=latency_ms,
                previous_hash=previous_hash,
                event_hash=event_hash,
            )
            if self.path is not None:
                self._append_to_file(event)
            self._events.append(event)
            return event

    def record_slippage(
        self,
        *,
        expected_price: float,
        actual_price: float,
        side: str,
        run_id: str,
        decision_id: str,
        timestamp: datetime | str | None = None,
    ) -> AuditEvent:
        if (
            not math.isfinite(expected_price)
            or not math.isfinite(actual_price)
            or expected_price <= 0
            or actual_price <= 0
        ):
            raise ValueError("Expected and actual prices must be finite and positive")
        if side not in {"long", "short"}:
            raise ValueError("side must be 'long' or 'short'")
        price_difference = actual_price - expected_price
        adverse_slippage = price_difference if side == "long" else -price_difference
        return self.record(
            "A5",
            "execution_slippage",
            {
                "expected_price": expected_price,
                "actual_price": actual_price,
                "price_difference": price_difference,
                "adverse_slippage": adverse_slippage,
                "absolute_slippage": abs(price_difference),
                "side": side,
            },
            run_id=run_id,
            decision_id=decision_id,
            timestamp=timestamp,
        )

    def verify_chain(self) -> bool:
        with self._lock:
            previous_hash = GENESIS_HASH
            for expected_sequence, event in enumerate(self._events, start=1):
                if (
                    event.sequence != expected_sequence
                    or event.previous_hash != previous_hash
                    or event.event_hash != self._hash(self._unsigned_fields(event))
                ):
                    return False
                previous_hash = event.event_hash
            return True

    def _load_and_verify(self) -> None:
        if self.path is None:
            return
        previous_hash = GENESIS_HASH
        with self.path.open("r", encoding="utf-8") as audit_file:
            for line_number, line in enumerate(audit_file, start=1):
                if not line.strip():
                    continue
                try:
                    stored = json.loads(line)
                    event = AuditEvent(
                        sequence=int(stored["sequence"]),
                        timestamp=self._coerce_timestamp(stored["timestamp"]),
                        run_id=stored["run_id"],
                        decision_id=stored["decision_id"],
                        component=stored["component"],
                        event_type=stored["event_type"],
                        payload_json=stored["payload_json"],
                        latency_ms=stored["latency_ms"],
                        previous_hash=stored["previous_hash"],
                        event_hash=stored["event_hash"],
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    raise ValueError(
                        f"Invalid audit record at line {line_number}"
                    ) from error
                if (
                    event.sequence != len(self._events) + 1
                    or event.previous_hash != previous_hash
                    or event.event_hash != self._hash(self._unsigned_fields(event))
                ):
                    raise ValueError(f"Audit hash-chain verification failed at line {line_number}")
                parsed_payload = json.loads(event.payload_json)
                if not isinstance(parsed_payload, dict):
                    raise ValueError(f"Invalid audit payload at line {line_number}")
                self._events.append(event)
                previous_hash = event.event_hash

    def _append_to_file(self, event: AuditEvent) -> None:
        if self.path is None:
            return
        serialized = json.dumps(
            {
                **self._unsigned_fields(event),
                "event_hash": event.event_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        with self.path.open("a", encoding="utf-8", newline="\n") as audit_file:
            audit_file.write(serialized + "\n")
            audit_file.flush()
            os.fsync(audit_file.fileno())

    @staticmethod
    def _coerce_timestamp(value: datetime | str | None) -> datetime:
        if value is None:
            parsed = datetime.now(timezone.utc)
        elif isinstance(value, str):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        elif isinstance(value, datetime):
            parsed = value
        else:
            raise TypeError("timestamp must be a datetime or ISO-8601 string")
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _unsigned_fields(event: AuditEvent) -> dict[str, Any]:
        return {
            "sequence": event.sequence,
            "timestamp": event.timestamp.isoformat(),
            "run_id": event.run_id,
            "decision_id": event.decision_id,
            "component": event.component,
            "event_type": event.event_type,
            "payload_json": event.payload_json,
            "latency_ms": event.latency_ms,
            "previous_hash": event.previous_hash,
        }

    @staticmethod
    def _hash(unsigned: Mapping[str, Any]) -> str:
        canonical = json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = ["AuditEvent", "AuditService", "GENESIS_HASH"]
