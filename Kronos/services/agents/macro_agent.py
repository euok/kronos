"""Strict news/event extraction and macro blackout management."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any


HIGH_IMPACT_EVENT_TYPES = frozenset(
    {
        "NFP",
        "CPI",
        "FOMC",
        "RateDecision",
        "PCE",
        "GDP",
        "Unemployment",
        "CentralBankDecision",
    }
)
EVENT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "event_type",
        "expected_impact",
        "confidence",
        "blackout_active",
        "scheduled_at",
    ],
    "properties": {
        "event_type": {"type": "string", "minLength": 1},
        "expected_impact": {"type": "number", "minimum": -1, "maximum": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "blackout_active": {"type": "boolean"},
        "scheduled_at": {"type": ["string", "null"], "format": "date-time"},
    },
}
EXTRACTION_PROMPT = (
    "Extract one macroeconomic event from the supplied item. Return only a JSON "
    "object matching this schema exactly: "
    '{"event_type":"NFP|CPI|FOMC|RateDecision|Other",'
    '"expected_impact":0.0,"confidence":0.0,'
    '"blackout_active":false,"scheduled_at":null}. '
    "expected_impact is a directional score in [-1, 1]; do not propose trades. "
    "scheduled_at must be an ISO-8601 datetime with timezone or null."
)
Extractor = Callable[[str, str], Mapping[str, Any] | str]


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
class MacroAssessment:
    """Validated macro context; intentionally contains no trading proposal."""

    event_type: str
    expected_impact: float
    confidence: float
    blackout_active: bool
    scheduled_at: datetime | None
    blackout_start: datetime | None
    blackout_end: datetime | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "expected_impact": self.expected_impact,
            "confidence": self.confidence,
            "blackout_active": self.blackout_active,
            "scheduled_at": (
                self.scheduled_at.isoformat() if self.scheduled_at is not None else None
            ),
            "blackout_start": (
                self.blackout_start.isoformat()
                if self.blackout_start is not None
                else None
            ),
            "blackout_end": (
                self.blackout_end.isoformat() if self.blackout_end is not None else None
            ),
        }


class MacroAgent:
    """Extract macro events through an injected LLM and enforce blackout windows.

    The extractor is application-supplied (for example, an internal LLM client).
    This module does not make network calls, and its public output cannot create
    a trade proposal.
    """

    def __init__(
        self,
        extractor: Extractor,
        *,
        blackout_before: timedelta = timedelta(minutes=30),
        blackout_after: timedelta = timedelta(minutes=30),
        high_impact_event_types: Iterable[str] = HIGH_IMPACT_EVENT_TYPES,
        max_confidence_adjustment: float = 0.25,
    ) -> None:
        if not callable(extractor):
            raise TypeError("extractor must be callable")
        if blackout_before < timedelta(0) or blackout_after < timedelta(0):
            raise ValueError("Blackout durations cannot be negative")
        if not math.isfinite(max_confidence_adjustment) or not (
            0 <= max_confidence_adjustment <= 1
        ):
            raise ValueError("max_confidence_adjustment must be in [0, 1]")
        self.extractor = extractor
        self.blackout_before = blackout_before
        self.blackout_after = blackout_after
        self.high_impact_event_types = frozenset(high_impact_event_types)
        self.max_confidence_adjustment = float(max_confidence_adjustment)
        self._blackout_windows: list[tuple[datetime, datetime, str]] = []

    @property
    def blackout_windows(self) -> tuple[tuple[datetime, datetime, str], ...]:
        """Return the scheduled high-impact release windows."""
        return tuple(self._blackout_windows)

    def set_blackout_window(
        self,
        event_time: datetime | str,
        *,
        event_type: str = "Manual",
        before: timedelta | None = None,
        after: timedelta | None = None,
    ) -> tuple[datetime, datetime]:
        """Register a UTC blackout around a macro release."""
        scheduled = _utc_datetime(event_time)
        before_duration = self.blackout_before if before is None else before
        after_duration = self.blackout_after if after is None else after
        if before_duration < timedelta(0) or after_duration < timedelta(0):
            raise ValueError("Blackout durations cannot be negative")
        window = (
            scheduled - before_duration,
            scheduled + after_duration,
            event_type,
        )
        self._blackout_windows = [
            existing
            for existing in self._blackout_windows
            if not (existing[0] == window[0] and existing[1] == window[1])
        ]
        self._blackout_windows.append(window)
        self._blackout_windows.sort(key=lambda item: item[0])
        return window[0], window[1]

    def is_blackout_active(self, now: datetime | str) -> bool:
        """Check all previously scheduled blackout windows at a UTC instant."""
        current_time = _utc_datetime(now)
        return any(
            start <= current_time <= end
            for start, end, _ in self._blackout_windows
        )

    def ingest(
        self,
        event_stream: Iterable[Mapping[str, Any]],
        *,
        now: datetime | str | None = None,
    ) -> list[MacroAssessment]:
        """Parse news/event records and return validated macro assessments."""
        current_time = _utc_datetime(now or datetime.now(timezone.utc))
        assessments = []
        for item in event_stream:
            if not isinstance(item, Mapping):
                raise TypeError("Each event stream item must be a mapping")
            text = item.get("text", item.get("content"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each event stream item must include non-empty text")
            source_time = item.get("timestamp")
            payload = self.extractor(EXTRACTION_PROMPT, text)
            assessment = self._parse_extraction(
                payload,
                source_time=source_time,
                now=current_time,
            )
            assessments.append(assessment)
        return assessments

    def _parse_extraction(
        self,
        payload: Mapping[str, Any] | str,
        *,
        source_time: datetime | str | None,
        now: datetime,
    ) -> MacroAssessment:
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError as error:
                raise ValueError("LLM output must be valid JSON") from error
        else:
            parsed = payload
        if not isinstance(parsed, Mapping):
            raise ValueError("LLM output must be a JSON object")
        required_fields = set(EVENT_JSON_SCHEMA["required"])
        if set(parsed) != required_fields:
            missing = sorted(required_fields.difference(parsed))
            extra = sorted(set(parsed).difference(required_fields))
            raise ValueError(f"Invalid event schema; missing={missing}, extra={extra}")

        event_type = parsed["event_type"]
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string")
        try:
            if isinstance(parsed["expected_impact"], bool) or isinstance(
                parsed["confidence"], bool
            ):
                raise ValueError("Impact and confidence must be numeric, not boolean")
            expected_impact = float(parsed["expected_impact"])
            confidence = float(parsed["confidence"])
        except (TypeError, ValueError) as error:
            raise ValueError("Impact and confidence must be numeric") from error
        if not math.isfinite(expected_impact) or not -1 <= expected_impact <= 1:
            raise ValueError("expected_impact must be a finite directional score in [-1, 1]")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be a finite number in [0, 1]")
        extracted_blackout = parsed["blackout_active"]
        if not isinstance(extracted_blackout, bool):
            raise ValueError("blackout_active must be a boolean")

        scheduled_value = parsed["scheduled_at"]
        if scheduled_value is None:
            scheduled_at = (
                _utc_datetime(source_time) if source_time is not None else None
            )
        elif isinstance(scheduled_value, str):
            scheduled_at = _utc_datetime(scheduled_value)
        else:
            raise ValueError("scheduled_at must be an ISO-8601 string or null")

        blackout_start = blackout_end = None
        scheduled_blackout_active = self.is_blackout_active(now)
        if (
            scheduled_at is not None
            and event_type in self.high_impact_event_types
        ):
            blackout_start, blackout_end = self.set_blackout_window(
                scheduled_at,
                event_type=event_type,
            )
            scheduled_blackout_active = (
                scheduled_blackout_active or blackout_start <= now <= blackout_end
            )

        return MacroAssessment(
            event_type=event_type.strip(),
            expected_impact=expected_impact,
            confidence=confidence,
            blackout_active=extracted_blackout or scheduled_blackout_active,
            scheduled_at=scheduled_at,
            blackout_start=blackout_start,
            blackout_end=blackout_end,
        )

    def adjust_confidence(
        self,
        confidence: float,
        *,
        adjustment: float,
    ) -> float:
        """Apply a bounded macro-context adjustment to a confidence score."""
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        if not math.isfinite(adjustment) or abs(adjustment) > self.max_confidence_adjustment:
            raise ValueError(
                "adjustment exceeds max_confidence_adjustment"
            )
        return min(1.0, max(0.0, confidence + adjustment))


__all__ = [
    "EVENT_JSON_SCHEMA",
    "EXTRACTION_PROMPT",
    "HIGH_IMPACT_EVENT_TYPES",
    "MacroAgent",
    "MacroAssessment",
]
