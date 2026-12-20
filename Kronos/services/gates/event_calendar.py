"""Fail-closed event calendar gate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json


@dataclass(frozen=True)
class EventCalendarGate:
    path: Path | None = None
    max_age: timedelta = timedelta(hours=24)

    def evaluate(self, timestamp: datetime | str) -> tuple[bool, str]:
        if self.path is None:
            return False, "event_calendar_missing"
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return False, "event_calendar_invalid"
            updated = datetime.fromisoformat(str(payload["updated_at"]).replace("Z", "+00:00"))
            now = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")) if isinstance(timestamp, str) else timestamp
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            if now.tzinfo is None:
                now = now.replace(tzinfo=timezone.utc)
            if abs((now.astimezone(timezone.utc) - updated.astimezone(timezone.utc)).total_seconds()) > self.max_age.total_seconds():
                return False, "event_calendar_stale"
            events = payload.get("events", ())
            if not isinstance(events, list):
                return False, "event_calendar_invalid"
            for event in events:
                if not isinstance(event, dict):
                    continue
                start = datetime.fromisoformat(str(event["starts_at"]).replace("Z", "+00:00"))
                end = datetime.fromisoformat(str(event["ends_at"]).replace("Z", "+00:00"))
                if start.tzinfo is None:
                    start = start.replace(tzinfo=timezone.utc)
                if end.tzinfo is None:
                    end = end.replace(tzinfo=timezone.utc)
                if start <= now <= end:
                    return False, "event_blackout_active"
            return True, "event_calendar_clear"
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return False, "event_calendar_missing_or_invalid"
