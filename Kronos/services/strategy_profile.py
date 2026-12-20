"""Frozen StrategyProfile loading and override tracking."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StrategyProfile:
    name: str
    symbol: str
    timeframe: str
    lookback: int
    pred_len: int
    risk_window: int
    n_paths: int
    spread_bps: float

    @classmethod
    def load(cls, path: str | Path) -> "StrategyProfile":
        profile_path = Path(path)
        raw = profile_path.read_text(encoding="utf-8")
        values = cls._parse_yaml_subset(raw)
        return cls(
            name=str(values["name"]),
            symbol=str(values["symbol"]),
            timeframe=str(values["timeframe"]),
            lookback=int(values["lookback"]),
            pred_len=int(values["pred_len"]),
            risk_window=int(values["risk_window"]),
            n_paths=int(values["n_paths"]),
            spread_bps=float(values["spread_bps"]),
        )

    @staticmethod
    def _parse_yaml_subset(raw: str) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip().strip("\"'")
        required = {"name", "symbol", "timeframe", "lookback", "pred_len", "risk_window", "n_paths", "spread_bps"}
        missing = required.difference(values)
        if missing:
            raise ValueError(f"Strategy profile missing fields: {sorted(missing)}")
        return values

    @property
    def sha256(self) -> str:
        canonical = (
            f"{self.name}|{self.symbol}|{self.timeframe}|{self.lookback}|"
            f"{self.pred_len}|{self.risk_window}|{self.n_paths}|{self.spread_bps}"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
