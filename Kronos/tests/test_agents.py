from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from services.agents.macro_agent import (
    MacroAgent,
    MacroAssessment,
    calculate_kaufman_efficiency_ratio,
    calculate_normalized_entropy,
    calculate_regime_permission_multiplier,
)
from services.agents.trigger_agent import (
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_order_blocks,
    detect_swing_points,
    evaluate_trade_setup,
    find_market_structure_setup,
)


def event_payload(**overrides):
    payload = {
        "event_type": "CPI",
        "expected_impact": 0.6,
        "confidence": 0.8,
        "blackout_active": False,
        "scheduled_at": "2025-01-02T15:00:00Z",
    }
    return {**payload, **overrides}


def macro_assessment(*, blackout=False, confidence=0.9):
    return MacroAssessment(
        event_type="CPI",
        expected_impact=0.4,
        confidence=confidence,
        blackout_active=blackout,
        scheduled_at=None,
        blackout_start=None,
        blackout_end=None,
    )


def structure_bars():
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 103.0],
            "high": [102.0, 102.0, 107.0],
            "low": [99.0, 99.0, 103.0],
            "close": [101.0, 100.0, 106.0],
        },
        index=pd.date_range("2025-01-01", periods=3, freq="h"),
    )


def trade_forecast(
    *,
    expected_close=120.0,
    entry=106.0,
    terminal_return_std=0.001,
):
    return {
        "entry_price": entry,
        "summary": {
            "confidence_score": 0.8,
            "path_summary": {
                "terminal_close_mean": expected_close,
                "terminal_return_std": terminal_return_std,
            },
        },
    }


def test_macro_agent_automatically_enforces_release_blackout():
    agent = MacroAgent(lambda prompt, text: event_payload())
    release = datetime(2025, 1, 2, 15, tzinfo=timezone.utc)

    during = agent.ingest(
        [{"text": "CPI is released at 15:00 UTC", "timestamp": release}],
        now=release - timedelta(minutes=15),
    )[0]
    after_window = agent.ingest(
        [{"text": "CPI is released at 15:00 UTC", "timestamp": release}],
        now=release + timedelta(minutes=31),
    )[0]

    assert during.blackout_active
    assert during.blackout_start == release - timedelta(minutes=30)
    assert during.blackout_end == release + timedelta(minutes=30)
    assert not after_window.blackout_active
    assert "trade_proposal" not in during.to_dict()


def test_macro_agent_respects_extractor_blackout_and_manual_windows():
    agent = MacroAgent(lambda prompt, text: event_payload(blackout_active=True))
    result = agent.ingest(
        [{"text": "Unscheduled risk event"}],
        now=datetime(2025, 1, 2, 15, tzinfo=timezone.utc),
    )[0]
    agent.set_blackout_window("2025-01-02T15:00:00Z")

    assert result.blackout_active
    assert agent.is_blackout_active(
        datetime(2025, 1, 2, 15, tzinfo=timezone.utc)
    )
    assert not agent.is_blackout_active(
        datetime(2025, 1, 2, 15, 31, tzinfo=timezone.utc)
    )


@pytest.mark.parametrize(
    "payload",
    [
        event_payload(confidence=1.1),
        event_payload(expected_impact=2),
        event_payload(unexpected="extra"),
        {key: value for key, value in event_payload().items() if key != "confidence"},
        event_payload(confidence=True),
    ],
)
def test_macro_agent_rejects_non_strict_extractor_schema(payload):
    agent = MacroAgent(lambda prompt, text: payload)

    with pytest.raises(ValueError):
        agent.ingest([{"text": "economic release"}])


def test_macro_agent_bounds_confidence_adjustments():
    agent = MacroAgent(lambda prompt, text: event_payload())

    assert agent.adjust_confidence(0.9, adjustment=0.2) == 1
    with pytest.raises(ValueError, match="exceeds"):
        agent.adjust_confidence(0.5, adjustment=0.3)


def test_normalized_entropy_blocks_noisy_returns_and_efficiency_measures_direction():
    rng = np.random.default_rng(42)
    noisy_prices = 100 * np.exp(np.cumsum(rng.uniform(-0.02, 0.02, 301)))
    entropy, blocked = calculate_normalized_entropy(noisy_prices)
    trending_prices = [100.0 + index for index in range(31)]
    ranging_prices = [100.0 + (index % 2) * 0.1 for index in range(31)]

    assert entropy > 0.93
    assert blocked
    assert calculate_kaufman_efficiency_ratio(trending_prices) == pytest.approx(1.0)
    assert calculate_kaufman_efficiency_ratio(ranging_prices) == pytest.approx(0.0)
    assert calculate_regime_permission_multiplier(noisy_prices) == 0


def test_regime_metrics_validate_windows_and_prices():
    with pytest.raises(ValueError, match="positive integer"):
        calculate_normalized_entropy([100, 101], n=0)
    with pytest.raises(ValueError, match="at least two"):
        calculate_kaufman_efficiency_ratio([100])


def test_swing_points_detect_strict_local_highs_and_lows():
    bars = pd.DataFrame(
        {
            "open": [9, 10, 9, 10, 9],
            "high": [10, 12, 11, 11, 10],
            "low": [8, 9, 7, 8, 8],
            "close": [9, 11, 8, 9, 9],
        }
    )

    points = detect_swing_points(bars, left_bars=1, right_bars=1)

    assert [(point.index, point.kind, point.price) for point in points] == [
        (1, "high", 12),
        (2, "low", 7),
    ]


def test_order_block_fvg_and_liquidity_sweep_detection():
    bars = pd.DataFrame(
        {
            "open": [100, 101, 103, 105, 102],
            "high": [102, 102, 107, 108, 106],
            "low": [99, 99, 103, 101, 100],
            "close": [101, 100, 106, 102, 103],
        }
    )
    blocks = detect_order_blocks(bars, lookback=2, body_multiplier=1.5)
    gaps = detect_fair_value_gaps(bars)
    sweep_bars = pd.DataFrame(
        {
            "open": [9, 10, 10, 12],
            "high": [10, 12, 11, 13],
            "low": [8, 9, 8.5, 9],
            "close": [9.5, 11, 9, 11.5],
        }
    )
    sweeps = detect_liquidity_sweeps(
        sweep_bars,
        left_bars=1,
        right_bars=1,
    )

    assert any(block.side == "long" and block.index == 1 for block in blocks)
    assert any(gap.side == "long" and gap.index == 2 for gap in gaps)
    assert any(sweep.side == "short" and sweep.index == 3 for sweep in sweeps)


def test_market_structure_setup_combines_order_block_and_fvg():
    setup = find_market_structure_setup(
        structure_bars(),
        left_bars=1,
        right_bars=1,
        order_block_lookback=2,
    )

    assert setup is not None
    assert setup.side == "long"
    assert setup.entry_zone == (102.0, 102.0)
    assert setup.invalidation_level < setup.entry_zone[0]
    assert setup.target_level > setup.entry_zone[1]
    assert set(setup.evidence) == {"order_block", "fair_value_gap"}


@pytest.mark.parametrize(
    ("forecast", "macro", "spread_normal", "expected_reason"),
    [
        (
            trade_forecast(expected_close=106.05),
            macro_assessment(),
            True,
            "net_edge_below_cost_hurdle",
        ),
        (
            trade_forecast(),
            macro_assessment(blackout=True),
            True,
            "macro_blackout_active",
        ),
        (
            trade_forecast(),
            macro_assessment(),
            False,
            "market_spread_abnormal",
        ),
    ],
)
def test_trigger_agent_rejects_when_any_non_structure_rule_fails(
    forecast, macro, spread_normal, expected_reason
):
    decision = evaluate_trade_setup(
        forecast,
        macro,
        structure_bars(),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=spread_normal,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert not decision.approved
    assert decision.proposal is None
    assert expected_reason in decision.rejection_reasons


def test_trigger_agent_rejects_without_valid_structure():
    bars = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0],
        }
    )

    decision = evaluate_trade_setup(
        trade_forecast(),
        macro_assessment(),
        bars,
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert not decision.approved
    assert "no_valid_same_direction_market_structure_setup" in decision.rejection_reasons


def test_trigger_agent_emits_proposal_only_when_all_gates_pass():
    decision = evaluate_trade_setup(
        trade_forecast(),
        macro_assessment(confidence=0.75),
        structure_bars(),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert decision.approved
    assert decision.kronos_edge == pytest.approx(14.0)
    assert decision.round_trip_cost == pytest.approx(0.04)
    assert decision.macro_adjusted_confidence == pytest.approx(0.6)
    assert decision.proposal is not None
    assert decision.proposal.side == "long"
    assert decision.proposal.risk_reward_ratio >= 1.5
    assert set(decision.proposal.to_dict()) == {
        "side",
        "entry_zone",
        "invalidation_level",
        "target_level",
        "risk_reward_ratio",
    }


def test_trigger_agent_requires_alpha_above_cost_plus_forecast_uncertainty():
    regime_multiplier = calculate_regime_permission_multiplier(
        structure_bars()["close"]
    )
    decision = evaluate_trade_setup(
        trade_forecast(
            expected_close=106.0 + 0.04 / regime_multiplier,
            terminal_return_std=0.0,
        ),
        macro_assessment(),
        structure_bars(),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert decision.kronos_edge * regime_multiplier == pytest.approx(
        decision.round_trip_cost
    )
    assert not decision.approved
    assert "net_edge_below_cost_hurdle" in decision.rejection_reasons


def test_trigger_agent_includes_forecast_uncertainty_in_net_edge_threshold():
    regime_multiplier = calculate_regime_permission_multiplier(
        structure_bars()["close"]
    )
    decision = evaluate_trade_setup(
        trade_forecast(
            expected_close=106.0 + 0.5 / regime_multiplier,
            terminal_return_std=0.01,
        ),
        macro_assessment(),
        structure_bars(),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert decision.kronos_edge * regime_multiplier > decision.round_trip_cost
    assert not decision.approved
    assert "net_edge_below_cost_hurdle" in decision.rejection_reasons


def test_trigger_agent_blocks_high_entropy_and_low_efficiency_regimes():
    rng = np.random.default_rng(7)
    noisy_close = 100 * np.exp(np.cumsum(rng.uniform(-0.02, 0.02, 301)))

    def bars_for(close):
        open_price = np.concatenate(([close[0]], close[:-1]))
        return pd.DataFrame(
            {
                "open": open_price,
                "high": np.maximum(open_price, close) * 1.002,
                "low": np.minimum(open_price, close) * 0.998,
                "close": close,
            }
        )

    high_entropy = evaluate_trade_setup(
        trade_forecast(),
        macro_assessment(),
        bars_for(noisy_close),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
    )
    low_efficiency_close = 100.0 + np.tile([0.0, 0.1], 151)
    low_efficiency = evaluate_trade_setup(
        trade_forecast(),
        macro_assessment(),
        bars_for(low_efficiency_close),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
    )

    assert "regime_blocked_high_entropy" in high_entropy.rejection_reasons
    assert not high_entropy.approved
    assert "low_market_efficiency" in low_efficiency.rejection_reasons
    assert not low_efficiency.approved


def test_short_setup_and_direction_must_align():
    decision = evaluate_trade_setup(
        trade_forecast(expected_close=90),
        macro_assessment(),
        structure_bars(),
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert not decision.approved
    assert "no_valid_same_direction_market_structure_setup" in decision.rejection_reasons
