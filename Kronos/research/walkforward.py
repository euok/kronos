"""Purged and embargoed expanding-window validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class WalkForwardFold:
    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    embargo: int
    config: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", _freeze(dict(self.config)))


def purged_walk_forward_splits(
    n_samples: int,
    *,
    n_splits: int,
    lookback: int,
    pred_len: int,
    embargo: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[WalkForwardFold, ...]:
    """Create expanding train prefixes with a horizon-safe purge/embargo gap."""
    for label, value in (
        ("n_samples", n_samples),
        ("n_splits", n_splits),
        ("lookback", lookback),
        ("pred_len", pred_len),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    minimum_embargo = lookback + pred_len
    actual_embargo = minimum_embargo if embargo is None else embargo
    if (
        isinstance(actual_embargo, bool)
        or not isinstance(actual_embargo, int)
        or actual_embargo < minimum_embargo
    ):
        raise ValueError(
            f"embargo must be at least lookback + pred_len ({minimum_embargo})"
        )
    test_size = n_samples // (n_splits + 1)
    if test_size < 1:
        raise ValueError("n_samples is too small for the requested fold count")
    first_test = n_samples - test_size * n_splits
    folds = []
    frozen_config = dict(config or {})
    for fold_index in range(n_splits):
        test_start = first_test + fold_index * test_size
        test_end = (
            n_samples
            if fold_index == n_splits - 1
            else test_start + test_size
        )
        train_end = test_start - actual_embargo
        if train_end <= 0:
            raise ValueError("not enough samples after purge/embargo for training")
        folds.append(
            WalkForwardFold(
                fold=fold_index,
                train_start=0,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                embargo=actual_embargo,
                config=frozen_config,
            )
        )
    return tuple(folds)


class TrialRegistry:
    """Append-only JSONL trial registry with deterministic config fingerprints."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def fingerprint(config: Mapping[str, Any]) -> str:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def record(
        self,
        *,
        trial_id: str,
        fold: WalkForwardFold,
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not trial_id:
            raise ValueError("trial_id must be non-empty")
        if not isinstance(fold, WalkForwardFold):
            raise TypeError("fold must be a WalkForwardFold")
        row = {
            "trial_id": trial_id,
            "fold": fold.fold,
            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "embargo": fold.embargo,
            "config": _thaw(_freeze(dict(config))),
            "config_sha256": self.fingerprint(config),
        }
        with self.path.open("a", encoding="utf-8", newline="\n") as registry:
            registry.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        return row
