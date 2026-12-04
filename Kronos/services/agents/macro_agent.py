"""Strict news/event extraction and macro blackout management."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np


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
ENTROPY_BLOCK_THRESHOLD = 0.93
PERMUTATION_ENTROPY_ORDER = 3
REGIME_LABELS = ("CALM", "ELEVATED", "STRESSED")
REGIME_PERMISSION = {
    "CALM": 1.0,
    "ELEVATED": 0.5,
    "STRESSED": 0.0,
}


def _validated_prices(prices: Any, *, name: str) -> np.ndarray:
    try:
        values = np.asarray(prices, dtype=float).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional sequence of prices") from error
    if values.size < 2 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{name} must contain at least two finite positive prices")
    return values


def _validated_returns(returns: Any, *, name: str = "returns") -> np.ndarray:
    try:
        values = np.asarray(returns, dtype=float).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional sequence") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return values


def calculate_permutation_entropy(
    returns: Any,
    *,
    order: int = PERMUTATION_ENTROPY_ORDER,
    lag: int = 1,
    n: int | None = None,
) -> float:
    """Calculate normalized Bandt-Pompe entropy from lagged return patterns."""
    if isinstance(order, bool) or order not in (3, 4):
        raise ValueError("order must be 3 or 4")
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError("lag must be a positive integer")
    if n is not None and (
        isinstance(n, bool) or not isinstance(n, int) or n < 1
    ):
        raise ValueError("n must be a positive integer")
    values = _validated_returns(returns)
    if n is not None:
        values = values[-n:]
    pattern_width = (order - 1) * lag + 1
    if values.size < pattern_width:
        return 0.0
    counts: dict[tuple[int, ...], int] = {}
    for start in range(values.size - pattern_width + 1):
        pattern_values = values[start : start + pattern_width : lag]
        pattern = tuple(int(index) for index in np.argsort(pattern_values, kind="stable"))
        counts[pattern] = counts.get(pattern, 0) + 1
    total = sum(counts.values())
    probabilities = np.asarray(
        [count / total for count in counts.values()],
        dtype=float,
    )
    entropy = -float(np.sum(probabilities * np.log2(probabilities)))
    maximum_entropy = math.log2(math.factorial(order))
    return min(1.0, max(0.0, entropy / maximum_entropy))


def calculate_normalized_entropy(
    prices: Any,
    n: int = 300,
    k: int = 5,
) -> tuple[float, bool]:
    """Return normalized permutation entropy of recent log returns.

    ``k`` remains accepted for compatibility with the earlier quantile-bin API;
    it no longer controls entropy estimation.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise ValueError("k must be an integer of at least two")
    values = _validated_prices(prices, name="prices")
    recent_prices = values[-(n + 1) :]
    returns = np.diff(np.log(recent_prices))
    normalized_entropy = calculate_permutation_entropy(returns)
    return normalized_entropy, normalized_entropy > ENTROPY_BLOCK_THRESHOLD


def calculate_kaufman_efficiency_ratio(prices: Any, n: int = 30) -> float:
    """Return Kaufman's efficiency ratio over the latest ``n`` price changes."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    values = _validated_prices(prices, name="prices")
    recent_prices = values[-(n + 1) :]
    path_length = float(np.abs(np.diff(recent_prices)).sum())
    if path_length == 0:
        return 0.0
    ratio = abs(float(recent_prices[-1] - recent_prices[0])) / path_length
    return min(1.0, max(0.0, ratio))


def calculate_regime_permission_multiplier(
    prices: Any,
    *,
    entropy_n: int = 300,
    entropy_bins: int = 5,
    efficiency_n: int = 30,
) -> float:
    """Combine low return entropy and directional efficiency into [0, 1]."""
    normalized_entropy, _ = calculate_normalized_entropy(
        prices,
        n=entropy_n,
        k=entropy_bins,
    )
    efficiency_ratio = calculate_kaufman_efficiency_ratio(
        prices,
        n=efficiency_n,
    )
    if normalized_entropy > ENTROPY_BLOCK_THRESHOLD:
        return 0.0
    return min(1.0, max(0.0, (1.0 - normalized_entropy) * efficiency_ratio))


@dataclass(frozen=True)
class RegimeSnapshot:
    permutation_entropy: float
    regime_label: str
    regime_permission_multiplier: float
    candidate_regime_label: str


class VolatilityRegimeClassifier:
    """Deterministic EWMA state filter with variance-pinned labels."""

    _ALPHAS = {"slow": 2 / 129, "fast": 2 / 9, "medium": 2 / 33}
    _TIE_ORDER = {"slow": 0, "fast": 1, "medium": 2}

    def __init__(self, *, confirmation_bars: int = 3) -> None:
        if (
            isinstance(confirmation_bars, bool)
            or not isinstance(confirmation_bars, int)
            or confirmation_bars < 1
        ):
            raise ValueError("confirmation_bars must be a positive integer")
        self.confirmation_bars = confirmation_bars
        self.reset()

    def reset(self) -> None:
        self._variances: dict[str, float] = {}
        self._pinned_variances: dict[str, float] = {}
        self._state_labels: dict[str, str] = {}
        self._regime_label = "ELEVATED"
        self._candidate_label = "ELEVATED"
        self._pending_label: str | None = None
        self._pending_count = 0

    @property
    def regime_label(self) -> str:
        return self._regime_label

    @property
    def candidate_regime_label(self) -> str:
        return self._candidate_label

    @property
    def permission_multiplier(self) -> float:
        return REGIME_PERMISSION[self._regime_label]

    @property
    def state_variances(self) -> Mapping[str, float]:
        """Return realized variance estimates keyed by pinned regime label."""
        return dict(self._pinned_variances)

    @property
    def state_labels(self) -> Mapping[str, str]:
        """Return each EWMA estimator's currently pinned label."""
        return dict(self._state_labels)

    def update(self, return_value: float) -> str:
        if not math.isfinite(return_value):
            raise ValueError("return_value must be finite")
        observed_variance = return_value * return_value
        if not self._variances:
            baseline = max(observed_variance, 1e-18)
            self._variances = {
                state: baseline
                for state in self._ALPHAS
            }
        else:
            for state, alpha in self._ALPHAS.items():
                self._variances[state] = (
                    (1 - alpha) * self._variances[state]
                    + alpha * observed_variance
                )

        ordered_states = sorted(
            self._variances,
            key=lambda state: (
                self._variances[state],
                self._TIE_ORDER[state],
            ),
        )
        self._state_labels = {
            state: label
            for label, state in zip(REGIME_LABELS, ordered_states)
        }
        scale = max(max(self._variances.values()), 1e-18)
        strict_step = max(scale * 1e-12, 1e-24)
        self._pinned_variances = {}
        prior_variance = -math.inf
        for label, state in zip(REGIME_LABELS, ordered_states):
            variance = max(self._variances[state], prior_variance + strict_step)
            self._pinned_variances[label] = variance
            prior_variance = variance

        self._candidate_label = self._state_labels["fast"]
        if self._candidate_label == self._regime_label:
            self._pending_label = None
            self._pending_count = 0
        elif self._candidate_label == self._pending_label:
            self._pending_count += 1
        else:
            self._pending_label = self._candidate_label
            self._pending_count = 1
        if self._pending_count >= self.confirmation_bars:
            self._regime_label = self._candidate_label
            self._pending_label = None
            self._pending_count = 0
        return self._regime_label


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
    permutation_entropy: float | None = None
    regime_label: str = "ELEVATED"
    regime_permission_multiplier: float = 0.5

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
            "permutation_entropy": self.permutation_entropy,
            "regime_label": self.regime_label,
            "regime_permission_multiplier": self.regime_permission_multiplier,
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
        self.regime_classifier = VolatilityRegimeClassifier()
        self._last_regime_close: float | None = None
        self._regime_returns: deque[float] = deque(maxlen=300)

    def reset_regime(self) -> None:
        """Reset the causal price state before beginning an independent replay."""
        self.regime_classifier.reset()
        self._last_regime_close = None
        self._regime_returns.clear()

    def update_regime(self, close: float) -> RegimeSnapshot:
        """Update regime state with one completed close, never future bars."""
        if isinstance(close, bool) or not math.isfinite(close) or close <= 0:
            raise ValueError("close must be finite and positive")
        if self._last_regime_close is not None:
            return_value = math.log(close / self._last_regime_close)
            self._regime_returns.append(return_value)
            self.regime_classifier.update(return_value)
        self._last_regime_close = float(close)
        return RegimeSnapshot(
            permutation_entropy=calculate_permutation_entropy(self._regime_returns),
            regime_label=self.regime_classifier.regime_label,
            regime_permission_multiplier=self.regime_classifier.permission_multiplier,
            candidate_regime_label=self.regime_classifier.candidate_regime_label,
        )

    @property
    def current_regime_snapshot(self) -> RegimeSnapshot:
        return RegimeSnapshot(
            permutation_entropy=calculate_permutation_entropy(self._regime_returns),
            regime_label=self.regime_classifier.regime_label,
            regime_permission_multiplier=self.regime_classifier.permission_multiplier,
            candidate_regime_label=self.regime_classifier.candidate_regime_label,
        )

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
    "ENTROPY_BLOCK_THRESHOLD",
    "EVENT_JSON_SCHEMA",
    "EXTRACTION_PROMPT",
    "HIGH_IMPACT_EVENT_TYPES",
    "MacroAgent",
    "MacroAssessment",
    "PERMUTATION_ENTROPY_ORDER",
    "REGIME_LABELS",
    "REGIME_PERMISSION",
    "RegimeSnapshot",
    "VolatilityRegimeClassifier",
    "calculate_kaufman_efficiency_ratio",
    "calculate_normalized_entropy",
    "calculate_permutation_entropy",
    "calculate_regime_permission_multiplier",
]
