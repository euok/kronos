"""Regime-gate block-rate reporting helper."""

from collections import Counter
from typing import Iterable, Mapping, Any


def regime_block_rate(decisions: Iterable[Mapping[str, Any]]) -> dict[str, object]:
    items = tuple(decisions)
    blocked = Counter(
        reason
        for item in items
        for reason in item.get("rejection_reasons", ())
        if reason in {
            "regime_blocked_high_entropy",
            "regime_stressed_halt",
            "low_market_efficiency",
        }
    )
    return {
        "decision_count": len(items),
        "regime_block_count": sum(
            bool(
                set(item.get("rejection_reasons", ())).intersection({
                    "regime_blocked_high_entropy",
                    "regime_stressed_halt",
                    "low_market_efficiency",
                })
            )
            for item in items
        ),
        "block_rate": (
            sum(
                bool(
                    set(item.get("rejection_reasons", ())).intersection({
                        "regime_blocked_high_entropy",
                        "regime_stressed_halt",
                        "low_market_efficiency",
                    })
                )
                for item in items
            ) / len(items)
            if items
            else 0.0
        ),
        "reasons": dict(blocked),
    }
