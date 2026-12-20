"""Persisted one-way intraday circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import os
import tempfile
from typing import Literal


BreakerLevel = Literal["L1", "L2", "L3", "L4", "NORMAL"]


@dataclass(frozen=True)
class CircuitBreaker:
    path: Path

    def level(self, drawdown_pct: float) -> BreakerLevel:
        if drawdown_pct >= 0.04:
            level: BreakerLevel = "L4"
        elif drawdown_pct >= 0.03:
            level = "L3"
        elif drawdown_pct >= 0.02:
            level = "L2"
        elif drawdown_pct >= 0.01:
            level = "L1"
        else:
            level = "NORMAL"
        persisted = self._read_level()
        return self._persisted_max(persisted, level)

    def _read_level(self) -> BreakerLevel:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            level = payload.get("level")
            return level if level in {"NORMAL", "L1", "L2", "L3", "L4"} else "NORMAL"
        except (OSError, json.JSONDecodeError, AttributeError):
            return "NORMAL"

    @staticmethod
    def _rank(level: BreakerLevel) -> int:
        return {"NORMAL": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4}[level]

    def _persisted_max(self, persisted: BreakerLevel, current: BreakerLevel) -> BreakerLevel:
        level = persisted if self._rank(persisted) >= self._rank(current) else current
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".circuit-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"level": level}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        return level
