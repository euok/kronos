import numpy as np
import pandas as pd
import pytest

from services.agents.macro_agent import (
    MacroAgent,
    MacroAssessment,
    VolatilityRegimeClassifier,
    calculate_permutation_entropy,
)
from services.agents.trigger_agent import (
    calibrate_horizon_risk_unit,
    evaluate_trade_setup,
)
from services.execution.exit_supervisor import ExitSupervisor
from services.instruments import InstrumentSpec, price_is_tick_aligned


def exit_spec():
    return InstrumentSpec(
        symbol="EXIT-TEST",
        asset_class="CRYPTO",
        tick_size=0.01,
        lot_step=0.1,
        min_lot=0.1,
        max_lot=100.0,
        max_notional_usd=1_000_000.0,
    )


def ohlc_bar(open_price, high, low, close):
    return {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
    }


def bar_frame(*bars):
    return pd.DataFrame(bars, columns=("open", "high", "low", "close"))


def make_position(supervisor, *, units=10.0):
    return supervisor.open_position(
        side="long",
        entry_price=100.0,
        units=units,
        stop_price=99.0,
        target_price=110.0,
        instrument_spec=exit_spec(),
    )


def test_permutation_entropy_separates_trend_from_white_noise():
    trend_returns = np.linspace(0.001, 0.02, 2_000)
    white_noise_returns = np.random.default_rng(42).normal(0, 0.01, 5_000)

    trend_entropy = calculate_permutation_entropy(trend_returns, order=3)
    noise_entropy = calculate_permutation_entropy(white_noise_returns, order=3)

    assert trend_entropy < 0.4
    assert noise_entropy > 0.9


def test_regime_labels_are_variance_pinned_and_hysteretic():
    classifier = VolatilityRegimeClassifier(confirmation_bars=3)
    for _ in range(10):
        classifier.update(0.001)
    assert classifier.regime_label == "ELEVATED"

    classifier.update(0.05)
    assert classifier.candidate_regime_label == "STRESSED"
    assert classifier.regime_label == "ELEVATED"
    classifier.update(0.05)
    assert classifier.regime_label == "ELEVATED"
    classifier.update(0.05)
    assert classifier.regime_label == "STRESSED"

    for _ in range(30):
        classifier.update(0.001)
        variances = classifier.state_variances
        assert variances["CALM"] < variances["ELEVATED"] < variances["STRESSED"]
    assert set(classifier.state_labels.values()) == {
        "CALM",
        "ELEVATED",
        "STRESSED",
    }


def test_macro_regime_uses_only_closes_fed_so_far():
    closes = [100.0, 100.1, 100.05, 100.3, 100.2]
    future_closes = [150.0, 80.0, 200.0]
    first = MacroAgent(lambda prompt, text: {})
    second = MacroAgent(lambda prompt, text: {})

    first_snapshot = None
    for close in closes:
        first_snapshot = first.update_regime(close)
        second.update_regime(close)
    snapshot_before_future = second.current_regime_snapshot
    for close in future_closes:
        second.update_regime(close)

    assert first_snapshot == snapshot_before_future
    assert first.current_regime_snapshot == snapshot_before_future
    assessment = MacroAssessment(
        event_type="Other",
        expected_impact=0,
        confidence=1,
        blackout_active=False,
        scheduled_at=None,
        blackout_start=None,
        blackout_end=None,
        permutation_entropy=first_snapshot.permutation_entropy,
        regime_label=first_snapshot.regime_label,
        regime_permission_multiplier=(
            first_snapshot.regime_permission_multiplier
        ),
    )
    assert assessment.to_dict()["permutation_entropy"] == pytest.approx(
        first_snapshot.permutation_entropy
    )
    assert assessment.to_dict()["regime_label"] == first_snapshot.regime_label
    assert "regime_permission_multiplier" in assessment.to_dict()


def test_horizon_risk_scales_with_pred_len_and_respects_structure():
    closes = np.asarray([100.0, 101.0, 99.0, 102.0, 98.0, 103.0])
    bars = pd.DataFrame(
        {
            "open": np.r_[closes[0], closes[:-1]],
            "high": np.maximum(closes, np.r_[closes[0], closes[:-1]]) + 0.2,
            "low": np.minimum(closes, np.r_[closes[0], closes[:-1]]) - 0.2,
            "close": closes,
        }
    )
    spec = exit_spec()
    stop_one, risk_one = calibrate_horizon_risk_unit(
        bars,
        side="long",
        entry_price=103.0,
        structural_stop=90.0,
        pred_len=1,
        instrument_spec=spec,
    )
    stop_sixteen, risk_sixteen = calibrate_horizon_risk_unit(
        bars,
        side="long",
        entry_price=103.0,
        structural_stop=90.0,
        pred_len=16,
        instrument_spec=spec,
    )
    _, structure_capped = calibrate_horizon_risk_unit(
        bars,
        side="long",
        entry_price=103.0,
        structural_stop=101.0,
        pred_len=1_000,
        instrument_spec=spec,
    )

    assert risk_sixteen > risk_one
    assert risk_sixteen <= 13.0
    assert structure_capped <= 2.0
    assert price_is_tick_aligned(stop_one, spec)
    assert price_is_tick_aligned(stop_sixteen, spec)


def test_trigger_rejects_alpha_that_does_not_clear_all_costs():
    bars = pd.DataFrame(
        {
            "open": [100.0, 101.0, 103.0],
            "high": [102.0, 102.0, 107.0],
            "low": [99.0, 99.0, 103.0],
            "close": [101.0, 100.0, 106.0],
        }
    )
    macro = MacroAssessment(
        event_type="Other",
        expected_impact=0,
        confidence=1,
        blackout_active=False,
        scheduled_at=None,
        blackout_start=None,
        blackout_end=None,
    )
    forecast = {
        "entry_price": 106.0,
        "summary": {
            "confidence_score": 0.9,
            "path_summary": {
                "terminal_close_mean": 106.1,
                "terminal_return_std": 0.001,
            },
        },
    }

    decision = evaluate_trade_setup(
        forecast,
        macro,
        bars,
        spread=0.01,
        slippage=0.01,
        commission=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={
            "left_bars": 1,
            "right_bars": 1,
            "order_block_lookback": 2,
        },
    )

    assert not decision.approved
    assert "net_edge_below_cost_hurdle" in decision.rejection_reasons


def test_exit_supervisor_scales_at_one_r_and_generates_collared_limits():
    supervisor = ExitSupervisor(max_hold_bars=5, max_slippage=0.02)
    position = make_position(supervisor)
    bar = ohlc_bar(100.2, 101.0, 100.2, 100.9)

    actions = supervisor.on_bar(
        position,
        bar,
        recent_bars=bar_frame(bar),
        fee_per_side_per_unit=0.01,
    )
    action = actions[0]

    assert action.reason == "PARTIAL_1R"
    assert action.units == 5.0
    assert not action.is_final
    assert position.remaining_units == 5.0
    assert position.partial_taken
    assert position.stop_price == 100.04
    assert action.order_type == "LIMIT"
    assert action.collar_low <= action.limit_price <= action.collar_high
    assert price_is_tick_aligned(action.limit_price, position.instrument_spec)


def test_exit_supervisor_trails_then_closes_at_the_trailing_stop():
    supervisor = ExitSupervisor(max_hold_bars=8)
    position = make_position(supervisor)
    first = ohlc_bar(100.2, 101.0, 100.2, 100.8)
    second = ohlc_bar(100.8, 101.6, 100.6, 101.3)
    history = bar_frame(first, second)

    supervisor.on_bar(
        position,
        first,
        recent_bars=bar_frame(first),
    )
    no_exit = supervisor.on_bar(position, second, recent_bars=history)
    trailing_stop = position.stop_price
    third = ohlc_bar(trailing_stop, trailing_stop + 0.2, trailing_stop - 0.1, trailing_stop + 0.1)
    actions = supervisor.on_bar(position, third, recent_bars=bar_frame(second, third))

    assert no_exit == ()
    assert position.trailing_stop_active
    assert trailing_stop > 100.0
    assert actions[0].reason == "TRAILING_STOP"
    assert actions[0].is_final
    assert actions[0].order_type == "LIMIT"
    assert actions[0].collar_low <= actions[0].limit_price <= actions[0].collar_high


def test_exit_supervisor_enforces_time_decay_and_stop_priority():
    supervisor = ExitSupervisor(max_hold_bars=2)
    position = make_position(supervisor)
    quiet = ohlc_bar(100.0, 100.4, 99.8, 100.2)

    assert supervisor.on_bar(
        position,
        quiet,
        recent_bars=bar_frame(quiet),
    ) == ()
    time_exit = supervisor.on_bar(
        position,
        quiet,
        recent_bars=bar_frame(quiet),
    )[0]
    assert time_exit.reason == "TIME_DECAY"
    assert time_exit.is_final
    assert time_exit.order_type == "LIMIT"

    stopped_position = make_position(ExitSupervisor(max_hold_bars=2))
    stop_bar = ohlc_bar(100.0, 110.0, 98.0, 100.0)
    stop_action = ExitSupervisor(max_hold_bars=2).on_bar(
        stopped_position,
        stop_bar,
        recent_bars=bar_frame(stop_bar),
    )[0]
    assert stop_action.reason == "STOP_LOSS"
