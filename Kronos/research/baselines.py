"""Small, deterministic benchmark strategies sharing one OHLC exit simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable, Literal

import numpy as np
import pandas as pd


Side = Literal["long", "short"]


@dataclass(frozen=True)
class BaselineTrade:
    entry_index: int
    exit_index: int
    side: Side
    entry_price: float
    exit_price: float
    exit_reason: str
    gross_return: float
    net_return: float
    mae: float
    mfe: float


def simulate_entries(
    frame: pd.DataFrame,
    entries: Iterable[tuple[int, Side]],
    *,
    stop_pct: float = 0.02,
    target_pct: float = 0.04,
    max_hold_bars: int = 20,
    round_trip_cost: float = 0.0,
) -> list[BaselineTrade]:
    """Simulate next-open entries with stop-first ambiguous-bar handling."""
    required = {"open", "high", "low", "close"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"frame must contain non-empty OHLC columns: {sorted(required)}")
    if not 0 < stop_pct < 1 or target_pct <= 0 or max_hold_bars < 1:
        raise ValueError("stop, target, and holding-period settings are invalid")
    if not math.isfinite(round_trip_cost) or round_trip_cost < 0:
        raise ValueError("round_trip_cost must be finite and non-negative")
    values = frame.loc[:, ["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("OHLC values must be finite and positive")
    results: list[BaselineTrade] = []
    for signal_index, side in entries:
        entry_index = signal_index + 1
        if side not in {"long", "short"}:
            raise ValueError("baseline side must be long or short")
        if entry_index >= len(frame):
            continue
        entry = float(values[entry_index, 0])
        stop = entry * (1 - stop_pct if side == "long" else 1 + stop_pct)
        target = entry * (1 + target_pct if side == "long" else 1 - target_pct)
        end_index = min(len(frame) - 1, entry_index + max_hold_bars - 1)
        exit_index = end_index
        exit_price = float(values[end_index, 3])
        exit_reason = "TIME"
        path_return = []
        side_sign = 1 if side == "long" else -1
        for index in range(entry_index, end_index + 1):
            high, low = float(values[index, 1]), float(values[index, 2])
            path_return.append(side_sign * (high / entry - 1))
            path_return.append(side_sign * (low / entry - 1))
            stop_hit = low <= stop if side == "long" else high >= stop
            target_hit = high >= target if side == "long" else low <= target
            if stop_hit:
                exit_index, exit_price, exit_reason = index, stop, "STOP"
                break
            if target_hit:
                exit_index, exit_price, exit_reason = index, target, "TARGET"
                break
        gross = (
            exit_price / entry - 1
            if side == "long"
            else entry / exit_price - 1
        )
        cost_fraction = round_trip_cost / entry
        results.append(
            BaselineTrade(
                entry_index=entry_index,
                exit_index=exit_index,
                side=side,
                entry_price=entry,
                exit_price=exit_price,
                exit_reason=exit_reason,
                gross_return=float(gross),
                net_return=float(gross - cost_fraction),
                mae=float(min(path_return, default=0.0)),
                mfe=float(max(path_return, default=0.0)),
            )
        )
    return results


def _ema_entries(close: pd.Series, fast: int, slow: int) -> list[tuple[int, Side]]:
    fast_ema = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    slow_ema = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    difference = fast_ema - slow_ema
    prior = difference.shift(1)
    entries: list[tuple[int, Side]] = []
    for index in range(1, len(close)):
        if not np.isfinite([difference.iloc[index], prior.iloc[index]]).all():
            continue
        if prior.iloc[index] <= 0 < difference.iloc[index]:
            entries.append((index, "long"))
        elif prior.iloc[index] >= 0 > difference.iloc[index]:
            entries.append((index, "short"))
    return entries


def _zscore_entries(
    close: pd.Series,
    *,
    window: int,
    entry_z: float,
) -> list[tuple[int, Side]]:
    mean = close.rolling(window, min_periods=window).mean()
    deviation = close.rolling(window, min_periods=window).std(ddof=1)
    zscore = (close - mean) / deviation.replace(0, np.nan)
    return [
        (index, "long" if value <= -entry_z else "short")
        for index, value in enumerate(zscore.to_numpy(dtype=float))
        if np.isfinite(value) and abs(value) >= entry_z
    ]


def run_baselines(
    frame: pd.DataFrame,
    *,
    seed: int = 42,
    random_entries: int = 100,
    random_permutations: int = 100,
    stop_pct: float = 0.02,
    target_pct: float = 0.04,
    max_hold_bars: int = 20,
    round_trip_cost: float = 0.0,
    zscore_window: int = 20,
    zscore_entry: float = 1.5,
) -> dict[str, object]:
    """Compare always-flat, random-entry, EMA-cross, and mean-reversion rules."""
    if random_entries < 0 or random_permutations < 1 or zscore_window < 2:
        raise ValueError("baseline sample counts/windows are invalid")
    close = pd.to_numeric(frame["close"], errors="raise")
    if close.empty or not np.isfinite(close.to_numpy(dtype=float)).all():
        raise ValueError("baseline close prices must be finite and non-empty")
    available = np.arange(max(zscore_window, 26), max(zscore_window, len(frame) - 1))
    if random_entries and available.size == 0:
        raise ValueError("not enough bars for random-entry baselines")
    rng = np.random.default_rng(seed)

    def evaluate(entries: Iterable[tuple[int, Side]]) -> list[dict[str, object]]:
        return [
            asdict(trade)
            for trade in simulate_entries(
                frame,
                entries,
                stop_pct=stop_pct,
                target_pct=target_pct,
                max_hold_bars=max_hold_bars,
                round_trip_cost=round_trip_cost,
            )
        ]

    random_distribution = []
    for _ in range(random_permutations):
        chosen = rng.choice(
            available,
            size=min(random_entries, available.size),
            replace=False,
        ) if random_entries else np.asarray([], dtype=int)
        sides = rng.choice(np.asarray(["long", "short"]), size=len(chosen))
        trades = evaluate(zip(chosen.tolist(), sides.tolist()))
        random_distribution.append(
            float(np.mean([trade["net_return"] for trade in trades]))
            if trades else 0.0
        )
    random_entries_selected = rng.choice(
        available,
        size=min(random_entries, available.size),
        replace=False,
    ) if random_entries else np.asarray([], dtype=int)
    random_sides = rng.choice(
        np.asarray(["long", "short"]),
        size=len(random_entries_selected),
    )
    return {
        "always_flat": [],
        "random_entry": evaluate(zip(
            random_entries_selected.tolist(),
            random_sides.tolist(),
        )),
        "random_entry_permutation_means": random_distribution,
        "ema_trend": evaluate(_ema_entries(close, fast=12, slow=26)),
        "zscore_mean_reversion": evaluate(
            _zscore_entries(close, window=zscore_window, entry_z=zscore_entry)
        ),
        "seed": seed,
        "exit_rules": {
            "stop_pct": stop_pct,
            "target_pct": target_pct,
            "max_hold_bars": max_hold_bars,
            "same_bar_policy": "stop_first",
            "round_trip_cost": round_trip_cost,
        },
    }
