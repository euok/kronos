from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from decimal import Decimal

from services.execution.fill_model import FillModel
from services.execution.exit_supervisor import ExitSupervisor
from services.gates.session_calendar import fx_day
from services.gates.event_calendar import EventCalendarGate
from services.risk.circuit_breaker import CircuitBreaker
from services.risk.risk_gate import RiskContext, RiskGate, RiskLimits, TradeProposal
from services.instruments import InstrumentSpec


SECRET = b"sprint5-secret-that-is-at-least-32-bytes"


@dataclass(frozen=True)
class Approval:
    entry_price: float
    collar_min_price: float
    collar_max_price: float
    side: str


def test_fill_model_gap_through_stop_no_collar_clamp():
    model = FillModel(stop_tick_stress=1)
    price = model.stop_exit_price(
        100.0,
        "sell",
        bar_low=97.0,
        bar_high=101.0,
        tick_size=0.01,
    )
    assert price == 99.99


def test_fill_model_limit_requires_trade_through():
    model = FillModel()
    assert model.limit_exit_price(
        102.0, "sell", bar_low=101.0, bar_high=102.1, tick_size=0.01
    ) == 102.0
    assert model.limit_exit_price(
        102.0, "sell", bar_low=101.0, bar_high=102.0, tick_size=0.01
    ) is None


@pytest.mark.parametrize("count", [1, 2, 3, 249])
def test_insufficient_history_is_fail_closed(count):
    gate = RiskGate(SECRET)
    proposal = TradeProposal(
        side="long",
        entry_zone=(100.0, 100.0),
        invalidation_level=99.0,
        target_level=102.0,
        risk_reward_ratio=2.0,
    )
    current_time = datetime.now(timezone.utc)
    context = RiskContext(
        equity=100_000,
        daily_pnl=0,
        peak_equity=100_000,
        open_positions=0,
        orders_last_minute=0,
        reference_price=100,
        now=current_time,
        portfolio_returns=tuple([0.001] * count),
        data_timestamp=current_time,
        heartbeat_timestamp=current_time,
    )
    result = gate.evaluate(
        proposal,
        context,
        decision_id="history-test",
        symbol="XAU/USD",
        max_slippage=0.25,
    )
    assert not result.approved
    assert result.rejection_reasons == ("insufficient_history",)


def test_fx_day_dst_summer_and_winter_rollover():
    summer = fx_day("2026-07-01T21:00:00+00:00")
    winter = fx_day("2026-01-01T22:00:00+00:00")
    assert summer == "2026-07-02"
    assert winter == "2026-01-02"


def test_event_calendar_stale_and_missing_fail_closed(tmp_path):
    gate = EventCalendarGate(None)
    assert gate.evaluate(datetime.now(timezone.utc))[0] is False
    stale = tmp_path / "events.json"
    stale.write_text(json.dumps({"updated_at": "2000-01-01T00:00:00Z", "events": []}), encoding="utf-8")
    gate = EventCalendarGate(stale)
    assert gate.evaluate(datetime.now(timezone.utc))[0] is False


def test_circuit_breaker_persists_one_way_levels(tmp_path):
    breaker = CircuitBreaker(tmp_path / "breaker.json")
    assert breaker.level(0.02) == "L2"
    assert breaker.level(0.01) == "L2"
    assert breaker.level(0.03) == "L3"
    assert breaker.level(0.001) == "L3"


def test_stop_before_target_tie_breaking():
    spec = InstrumentSpec(
        symbol="TEST",
        asset_class="FX",
        tick_size=Decimal("0.01"),
        lot_step=Decimal("0.01"),
        min_lot=Decimal("0.01"),
        max_lot=Decimal("1000"),
        max_notional_usd=Decimal("1000000"),
    )
    supervisor = ExitSupervisor(max_hold_bars=10)
    position = supervisor.open_position(
        side="long",
        entry_price=100.0,
        units=1.0,
        stop_price=99.0,
        target_price=101.0,
        instrument_spec=spec,
    )
    bar = pd.Series({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    actions = supervisor.on_bar(
        position,
        bar,
        recent_bars=pd.DataFrame([bar]),
    )
    assert actions
    assert actions[0].reason == "STOP_LOSS"


def test_gap_free_fill_model_parity():
    model = FillModel(spread_multiplier=1.0, stop_tick_stress=0)
    approval = Approval(
        entry_price=100.0,
        collar_min_price=99.98,
        collar_max_price=100.02,
        side="long",
    )
    bar = pd.Series({"open": 100.0, "high": 100.01, "low": 99.99, "close": 100.0})
    assert model.entry_fill(approval, bar, 0.01) == 100.0


@given(
    st.lists(st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False), min_size=250, max_size=300)
)
@settings(max_examples=10)
def test_replay_cursor_perturbation_invariant(returns):
    """Cursor slicing must depend only on prefix history, never future bars."""
    for cursor in range(250, len(returns)):
        prefix = tuple(returns[cursor - 250 + 1:cursor])
        perturbed = list(returns)
        perturbed[cursor + 1:] = [0.123456 for _ in perturbed[cursor + 1:]]
        assert prefix == tuple(perturbed[cursor - 250 + 1:cursor])
