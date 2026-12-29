from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from decimal import Decimal

import pandas as pd
import pytest

from services.agents.macro_agent import MacroAgent
from services.agents.trigger_agent import TradeProposal, TriggerDecision, quantize_trade_proposal
from services.audit.audit_service import AuditService
from services.execution.oms import MockBroker, OrderManagementSystem
from services.instruments import (
    DEFAULT_INSTRUMENTS,
    InstrumentSpec,
    quantize_price,
    quantize_quantity,
    register_replay_instrument,
)
from services.replay.replay_runner import ReplayConfig, ReplayRunner
from services.risk.risk_gate import RiskContext, RiskGate, RiskLimits


SECRET = b"instruments-test-risk-secret-with-32-bytes"
NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def spec(
    symbol="CUSTOM",
    *,
    tick_size=0.01,
    lot_step=0.0001,
    min_lot=0.0001,
    max_lot=100.0,
    max_notional_usd=1_000_000.0,
    settlement_mode="T+0",
):
    return InstrumentSpec(
        symbol=symbol,
        asset_class="CRYPTO",
        tick_size=tick_size,
        lot_step=lot_step,
        min_lot=min_lot,
        max_lot=max_lot,
        max_notional_usd=max_notional_usd,
        settlement_mode=settlement_mode,
    )


def context(**updates):
    values = {
        "equity": 100_000.0,
        "daily_pnl": 0.0,
        "peak_equity": 100_000.0,
        "open_positions": 0,
        "orders_last_minute": 0,
        "reference_price": 10_000.0,
        "now": NOW,
        "portfolio_returns": (-0.001, 0.0, 0.001),
        "data_timestamp": NOW,
        "heartbeat_timestamp": NOW,
    }
    return RiskContext(**{**values, **updates})


def proposal(*, entry=10_000.0, stop=9_900.0, target=10_200.0):
    return TradeProposal(
        side="long",
        entry_zone=(entry, entry),
        invalidation_level=stop,
        target_level=target,
        risk_reward_ratio=2.0,
    )


def evaluate(risk_gate, trade, *, symbol, **context_overrides):
    return risk_gate.evaluate(
        trade,
        context(**context_overrides),
        decision_id="boundary-test",
        symbol=symbol,
        risk_pct=0.0025,
        contract_value=1.0,
        max_slippage=0.0,
    )


def test_price_and_quantity_quantization_are_decimal_exact():
    btc = DEFAULT_INSTRUMENTS["BTC/USDT"]

    assert quantize_price(Decimal("100.001"), btc, "buy") == 100.01
    assert quantize_price(Decimal("100.009"), btc, "sell") == 100.0
    assert quantize_quantity(Decimal("1.23459"), btc) == 1.2345
    assert quantize_trade_proposal(
        TradeProposal(
            side="long",
            entry_zone=(100.001, 100.002),
            invalidation_level=99.001,
            target_level=102.009,
            risk_reward_ratio=2.0,
        ),
        btc,
    ) == TradeProposal(
        side="long",
        entry_zone=(100.01, 100.01),
        invalidation_level=99.0,
        target_level=102.0,
        risk_reward_ratio=pytest.approx(1.99 / 1.01),
    )


def test_default_registry_and_limits_digest_are_explicit_and_deterministic():
    assert DEFAULT_INSTRUMENTS["XAU/USD"].contract_multiplier == Decimal("100.0")
    assert DEFAULT_INSTRUMENTS["EUR/USD"].lot_step == Decimal("1000.0")
    assert DEFAULT_INSTRUMENTS["BTC/USDT"].max_notional_usd == Decimal("100000.0")
    assert RiskGate(SECRET).limits_digest == RiskGate(SECRET).limits_digest


def test_replay_registry_and_risk_gate_reject_t_plus_one():
    t_plus_one = spec("NEXT-DAY", settlement_mode="T+1")
    with pytest.raises(ValueError, match="T\\+0"):
        register_replay_instrument(t_plus_one)

    risk_gate = RiskGate(SECRET, instrument_specs={"NEXT-DAY": t_plus_one}, minimum_history=2)
    result = evaluate(risk_gate, proposal(), symbol="NEXT-DAY")

    assert not result.approved
    assert result.rejection_reasons == ("instrument_not_intraday_eligible",)


def test_risk_limits_and_active_instrument_registry_are_immutable():
    mutable_tiers = [[0.01, 0.75], [0.02, 0.50], [0.03, 0.25]]
    limits = RiskLimits(drawdown_tiers=mutable_tiers)
    mutable_tiers[0][1] = 0.01
    risk_gate = RiskGate(SECRET, limits=limits)

    with pytest.raises(AttributeError):
        risk_gate.limits = RiskLimits()
    with pytest.raises(FrozenInstanceError):
        risk_gate.limits.max_open_positions = 100
    with pytest.raises(TypeError):
        risk_gate.limits.drawdown_tiers[0][1] = 0.01
    assert risk_gate.limits.drawdown_tiers[0][1] == 0.75
    with pytest.raises(TypeError):
        risk_gate.instrument_specs["OTHER"] = spec("OTHER")


@pytest.mark.parametrize(
    ("instrument", "trade", "reason"),
    [
        (
            spec("CAP", max_notional_usd=1_000.0),
            proposal(),
            "max_notional_usd_exceeded",
        ),
        (
            spec(
                "MINIMUM",
                lot_step=1.0,
                min_lot=1.0,
                max_lot=1_000.0,
            ),
            proposal(stop=9_000.0),
            "quantity_below_min_lot",
        ),
    ],
)
def test_risk_gate_rejects_notional_and_minimum_lot_violations(
    instrument,
    trade,
    reason,
):
    registry = register_replay_instrument(instrument)
    risk_gate = RiskGate(SECRET, instrument_specs=registry, minimum_history=2)
    result = evaluate(risk_gate, trade, symbol=instrument.symbol)

    assert not result.approved
    assert result.approval is None
    assert result.rejection_reasons == (reason,)


def test_risk_gate_rejects_prices_that_do_not_conform_to_tick():
    custom = spec("OFF-TICK")
    risk_gate = RiskGate(
        SECRET,
        instrument_specs=register_replay_instrument(custom),
        minimum_history=2,
    )
    result = evaluate(
        risk_gate,
        proposal(entry=10_000.001),
        symbol="OFF-TICK",
    )

    assert not result.approved
    assert result.rejection_reasons == ("price_not_on_tick",)


def test_xauusdt_registry_is_t0_and_replay_startup_accepts_symbol(tmp_path):
    class Forecaster:
        def forecast(self, **kwargs):
            return {"status": "test"}

    risk_gate = RiskGate(SECRET, minimum_history=2)
    instrument = risk_gate.get_instrument_spec("XAUUSDT")
    assert instrument is not None
    assert instrument.settlement_mode == "T+0"
    assert instrument.asset_class == "METALS"
    assert instrument.tick_size == Decimal("0.01")
    assert instrument.lot_step == Decimal("0.01")
    assert instrument.min_lot == Decimal("0.01")
    assert instrument.max_lot == Decimal("50.00")
    assert instrument.contract_multiplier == Decimal("100.0")
    assert instrument.max_notional_usd == Decimal("250000.0")

    oms = OrderManagementSystem(
        risk_gate,
        MockBroker(),
        auto_reconcile=False,
    )
    audit = AuditService(tmp_path / "digest-audit.jsonl")
    bars = pd.DataFrame(
        {
            "timestamps": pd.date_range(
                "2026-12-03T12:00:00Z",
                periods=4,
                freq="min",
            ),
            "open": [100.0, 100.1, 100.2, 100.3],
            "high": [100.2, 100.3, 100.4, 100.5],
            "low": [99.8, 99.9, 100.0, 100.1],
            "close": [100.1, 100.2, 100.3, 100.4],
            "volume": [1.0, 1.0, 1.0, 1.0],
        }
    )

    def no_trade(*args, **kwargs):
        return TriggerDecision(
            approved=False,
            proposal=None,
            rejection_reasons=("test_no_trade",),
            kronos_edge=0.0,
            round_trip_cost=0.0,
            macro_adjusted_confidence=0.0,
        )

    runner = ReplayRunner(
        forecaster=Forecaster(),
        macro_agent=MacroAgent(lambda prompt, text: {}),
        risk_gate=risk_gate,
        oms=oms,
        audit_service=audit,
        config=ReplayConfig(lookback=2, pred_len=1),
        trigger_evaluator=no_trade,
    )
    try:
        runner.run(bars, symbol="XAUUSDT", seed=77)
        startup = next(
            event
            for event in audit.events
            if event.event_type == "replay_started"
        )
    finally:
        oms.shutdown()

    assert startup.payload["limits_digest"] == risk_gate.limits_digest
    assert len(startup.payload["limits_digest"]) == 64


def test_replay_quantizes_trigger_prices_before_risk_and_oms(tmp_path):
    class Forecaster:
        def forecast(self, **kwargs):
            return {"status": "test"}

    custom = spec(
        "CUSTOM",
        max_lot=1_000.0,
        max_notional_usd=1_000_000.0,
    )
    risk_gate = RiskGate(
        SECRET,
        instrument_specs=register_replay_instrument(custom),
        minimum_history=2,
    )
    broker = MockBroker()
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    audit = AuditService(tmp_path / "quantized-replay.jsonl")
    bars = pd.DataFrame(
        {
            "timestamps": pd.date_range(
                "2026-12-03T12:00:00Z",
                periods=4,
                freq="min",
            ),
            "open": [100.0, 100.1, 100.2, 100.3],
            "high": [100.2, 100.3, 100.4, 100.5],
            "low": [99.8, 99.9, 100.0, 100.1],
            "close": [100.1, 100.2, 100.3, 100.4],
            "volume": [1.0, 1.0, 1.0, 1.0],
        }
    )

    def unquantized_trade(*args, **kwargs):
        return TriggerDecision(
            approved=True,
            proposal=TradeProposal(
                side="long",
                entry_zone=(101.001, 101.002),
                invalidation_level=100.001,
                target_level=103.009,
                risk_reward_ratio=2.0,
            ),
            rejection_reasons=(),
            kronos_edge=1.0,
            round_trip_cost=0.0,
            macro_adjusted_confidence=1.0,
        )

    runner = ReplayRunner(
        forecaster=Forecaster(),
        macro_agent=MacroAgent(lambda prompt, text: {}),
        risk_gate=risk_gate,
        oms=oms,
        audit_service=audit,
        config=ReplayConfig(lookback=3, pred_len=1),
        trigger_evaluator=unquantized_trade,
    )
    try:
        runner.run(bars, symbol="CUSTOM", seed=78)
        trigger_event = next(
            event
            for event in audit.events
            if event.event_type == "trigger_decision"
        )
        risk_event = next(
            event
            for event in audit.events
            if event.event_type == "risk_approval"
        )
    finally:
        oms.shutdown()

    assert trigger_event.payload["proposal"]["entry_zone"] == [101.01, 101.01]
    assert trigger_event.payload["proposal"]["invalidation_level"] == 100.0
    assert trigger_event.payload["proposal"]["target_level"] == 103.0
    assert risk_event.payload["approved"] is True
    assert (
        Decimal(str(risk_event.payload["approval"]["units"]))
        % Decimal("0.0001")
        == 0
    )
