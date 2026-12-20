"""DST-safe FX session and FX-day helpers."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


FX_TIMEZONE = ZoneInfo("America/New_York")
FX_DAY_ROLL_TIME = time(hour=17, minute=0)


def fx_day(timestamp: datetime | str) -> str:
    """Return the FX trading day (DST-safe 17:00 America/New_York rollover)."""
    value = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")) if isinstance(timestamp, str) else timestamp
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    local = value.astimezone(FX_TIMEZONE)
    day = local.date()
    if local.timetz().replace(tzinfo=None) >= FX_DAY_ROLL_TIME:
        day += timedelta(days=1)
    return day.isoformat()


def session_gate(timestamp: datetime | str, *, stale: bool = False) -> tuple[bool, str]:
    if stale:
        return False, "calendar_stale"
    value = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")) if isinstance(timestamp, str) else timestamp
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    local = value.astimezone(FX_TIMEZONE)
    if local.weekday() >= 5:
        return False, "session_closed_weekend"
    if local.time() < time(17, 0) and local.weekday() == 4:
        return False, "session_closed_before_sunday_roll"
    return True, "session_open"
