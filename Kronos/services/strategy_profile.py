"""Frozen StrategyProfile loading and override tracking."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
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
    volatility_target: float = 0.01
    volatility_min_multiplier: float = 0.5
    volatility_max_multiplier: float = 1.25
    taker_fee_bps: float = 0.02
    maker_fee_bps: float = 0.02
    funding_drag_bps_per_8h: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or not self.symbol:
            raise ValueError("profile name and symbol must be non-empty")
        if self.lookback < 1 or self.pred_len < 1 or self.risk_window < 250:
            raise ValueError("profile lookback/pred_len/risk_window are invalid")
        if self.n_paths < 100:
            raise ValueError("profile n_paths must be at least 100")
        if not math.isfinite(self.spread_bps) or self.spread_bps < 0:
            raise ValueError("profile spread_bps must be finite and non-negative")
        if (
            not math.isfinite(self.volatility_target)
            or not math.isfinite(self.volatility_min_multiplier)
            or not math.isfinite(self.volatility_max_multiplier)
            or self.volatility_target <= 0
            or self.volatility_min_multiplier <= 0
            or self.volatility_min_multiplier > self.volatility_max_multiplier
        ):
            raise ValueError("profile volatility settings are invalid")
        for name in (
            "taker_fee_bps",
            "maker_fee_bps",
            "funding_drag_bps_per_8h",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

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
            volatility_target=float(values.get("volatility_target", 0.01)),
            volatility_min_multiplier=float(
                values.get("volatility_min_multiplier", 0.5)
            ),
            volatility_max_multiplier=float(
                values.get("volatility_max_multiplier", 1.25)
            ),
            taker_fee_bps=float(values.get("taker_fee_bps", 0.02)),
            maker_fee_bps=float(values.get("maker_fee_bps", 0.02)),
            funding_drag_bps_per_8h=float(
                values.get("funding_drag_bps_per_8h", 0.0)
            ),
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
        required = {
            "name", "symbol", "timeframe", "lookback", "pred_len",
            "risk_window", "n_paths", "spread_bps",
        }
        missing = required.difference(values)
        if missing:
            raise ValueError(f"Strategy profile missing fields: {sorted(missing)}")
        return values

    @property
    def sha256(self) -> str:
        canonical = (
            f"{self.name}|{self.symbol}|{self.timeframe}|{self.lookback}|"
            f"{self.pred_len}|{self.risk_window}|{self.n_paths}|{self.spread_bps}"
            f"|{self.volatility_target}|{self.volatility_min_multiplier}"
            f"|{self.volatility_max_multiplier}"
            f"|{self.taker_fee_bps}|{self.maker_fee_bps}"
            f"|{self.funding_drag_bps_per_8h}"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
