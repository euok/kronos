from dataclasses import replace
from datetime import datetime, timedelta, timezone
import random

import pytest

from services.agents.trigger_agent import TradeProposal
from services.execution.oms import (
    DuplicateDecisionError,
    InvalidApprovalError,
    BrokerPosition,
    MockBroker,
    OrderManagementSystem,
    ReconciliationHaltedError,
    OrderState,
)
from services.instruments import InstrumentSpec, register_replay_instrument
from services.risk.risk_gate import (
    EventBlackout,
    RiskContext,
    RiskGate,
    RiskLimits,
    RiskMode,
)


NOW = datetime(2026, 11, 7, 12, 0, tzinfo=timezone.utc)
SECRET = b"unit-test-risk-key-with-at-least-32-bytes"
TEST_INSTRUMENTS = register_replay_instrument(
    InstrumentSpec(
        symbol="TEST",
        asset_class="FX",
        tick_size=0.01,
        lot_step=0.01,
        min_lot=0.01,
        max_lot=1_000_000.0,
        max_notional_usd=1_000_000_000.0,
    )
)


def proposal(*, side="long", entry=100.0, stop=95.0, target=110.0):
    return TradeProposal(
        side=side,
        entry_zone=(entry, entry),
        invalidation_level=stop,
        target_level=target,
        risk_reward_ratio=2.0,
    )


def context(**overrides):
    values = {
        "equity": 100_000.0,
        "daily_pnl": 0.0,
        "peak_equity": 100_000.0,
        "open_positions": 0,
        "orders_last_minute": 0,
        "reference_price": 100.0,
        "now": NOW,
        "event_blackouts": (),
        "portfolio_returns": (-0.001, -0.0005, 0.0, 0.0005, 0.001),
        "data_timestamp": NOW,
        "heartbeat_timestamp": NOW,
        "max_data_age_seconds": 300.0,
    }
    return RiskContext(**{**values, **overrides})


def gate(**kwargs):
    kwargs.setdefault("instrument_specs", TEST_INSTRUMENTS)
    kwargs.setdefault("minimum_history", 2)
    return RiskGate(SECRET, **kwargs)


def approve(
    risk_gate=None,
    *,
    proposal_data=None,
    context_data=None,
    decision_id="decision-1",
    risk_pct=0.0025,
    contract_value=1.0,
    max_slippage=0.25,
):
    return (risk_gate or gate()).evaluate(
        proposal_data or proposal(),
        context_data or context(),
        decision_id=decision_id,
        symbol="TEST",
        risk_pct=risk_pct,
        contract_value=contract_value,
        max_slippage=max_slippage,
    )


def test_risk_gate_sizes_positions_from_stop_distance_and_signs_approval():
    risk_gate = gate()
    result = approve(risk_gate, risk_pct=0.005, contract_value=2.0)

    assert result.approved
    assert result.approval is not None
    assert result.units == pytest.approx((100_000 * 0.005) / (5 * 2))
    assert result.risk_amount == pytest.approx(500)
    assert result.approval.stop == 95.0
    assert result.approval.target == 110.0
    assert result.approval.max_slippage == 0.25
    assert risk_gate.verify_approval(result.approval, now=NOW)


def test_portfolio_var_es_requires_more_than_one_return_observation():
    risk_gate = gate()

    with pytest.raises(ValueError, match="at least 2 observations"):
        risk_gate._portfolio_var_es(
            context(portfolio_returns=(-0.001,)),
            proposed_loss=250.0,
        )

    result = approve(
        risk_gate,
        context_data=context(portfolio_returns=(-0.001, 0.001)),
    )
    assert result.approved


def test_risk_gate_includes_existing_open_position_risk_in_var_and_es():
    risk_gate = gate(
        limits=RiskLimits(
            max_var_pct_equity=0.01,
            max_es_pct_equity=0.02,
        )
    )

    baseline = approve(risk_gate)
    with_open_risk = approve(
        risk_gate,
        context_data=context(open_position_risk=800.0),
    )

    assert baseline.approved
    assert not with_open_risk.approved
    assert "portfolio_var_limit_exceeded" in with_open_risk.rejection_reasons


def test_hmac_approval_is_bound_to_secret_fields_and_expiry():
    risk_gate = gate()
    result = approve(risk_gate)
    assert result.approval is not None
    approval = result.approval

    assert not RiskGate(b"different-unit-test-key-with-32-bytes").verify_approval(
        approval,
        now=NOW,
    )
    assert not risk_gate.verify_approval(
        replace(approval, target=approval.target + 1),
        now=NOW,
    )
    assert not risk_gate.verify_approval(
        approval,
        now=approval.expires_at + timedelta(microseconds=1),
    )


@pytest.mark.parametrize(
    ("side", "zone", "stop", "target", "approved_entry", "expected_units"),
    [
        ("long", (100.0, 105.0), 95.0, 115.0, 102.5, 66.66),
        ("short", (95.0, 100.0), 105.0, 85.0, 97.5, 66.66),
    ],
)
def test_position_size_uses_signed_entry_price_for_stop_risk(
    side, zone, stop, target, approved_entry, expected_units
):
    proposal_data = TradeProposal(
        side=side,
        entry_zone=zone,
        invalidation_level=stop,
        target_level=target,
        risk_reward_ratio=2.0,
    )
    result = approve(
        gate(limits=RiskLimits(price_collar_pct=0.1)),
        proposal_data=proposal_data,
        context_data=context(reference_price=sum(zone) / 2),
        risk_pct=0.005,
    )

    assert result.approved
    assert result.units == pytest.approx(expected_units)
    assert result.units * abs(approved_entry - stop) <= 100_000 * 0.005
    assert result.approval.entry_price == pytest.approx(sum(zone) / 2)


def test_property_position_sizing_never_exceeds_requested_risk():
    rng = random.Random(1717)
    risk_gate = gate()

    for index in range(100):
        equity = rng.uniform(10_000, 1_000_000)
        stop_distance = round(rng.uniform(0.1, 25.0), 2)
        contract_value = rng.uniform(0.1, 10.0)
        risk_pct = rng.uniform(0.0025, 0.005)
        entry = round(rng.uniform(100, 500), 2)
        result = approve(
            risk_gate,
            proposal_data=proposal(
                entry=entry,
                stop=round(entry - stop_distance, 2),
                target=round(entry + 2 * stop_distance, 2),
            ),
            context_data=context(equity=equity, peak_equity=equity, reference_price=entry),
            decision_id=f"property-{index}",
            risk_pct=risk_pct,
            contract_value=contract_value,
        )

        assert result.approved
        assert result.units * stop_distance * contract_value <= equity * risk_pct * (1 + 1e-12)
        assert risk_gate.verify_approval(result.approval, now=NOW)


def test_gate_vetoes_risk_pct_outside_supported_range():
    for risk_pct in (0.00249, 0.00501, 0.01):
        with pytest.raises(ValueError, match="risk_pct"):
            approve(risk_pct=risk_pct)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"daily_pnl": -2_000.0}, "daily_loss_limit_exceeded"),
        ({"equity": 79_000.0}, "maximum_drawdown_exceeded"),
        ({"open_positions": 5}, "maximum_open_positions_reached"),
        ({"orders_last_minute": 10}, "maximum_orders_per_minute_reached"),
        ({"reference_price": 110.0}, "price_collar_breached"),
        (
            {
                "event_blackouts": (
                    EventBlackout(NOW - timedelta(minutes=5), NOW + timedelta(minutes=5)),
                )
            },
            "event_blackout_active",
        ),
    ],
)
def test_guardrails_veto_without_issuing_approval(updates, reason):
    result = approve(context_data=context(**updates))

    assert not result.approved
    assert result.approval is None
    assert result.units == 0
    assert reason in result.rejection_reasons


def test_gate_enforces_historical_var_and_expected_shortfall_limits():
    strict_limits = RiskLimits(
        max_var_pct_equity=0.01,
        max_es_pct_equity=0.01,
    )
    result = approve(
        gate(limits=strict_limits),
        context_data=context(portfolio_returns=(-0.03, -0.02, -0.01, 0.0, 0.001)),
    )

    assert not result.approved
    assert result.approval is None
    assert result.portfolio_var > 1_000
    assert result.portfolio_es > 1_000
    assert "portfolio_var_limit_exceeded" in result.rejection_reasons
    assert "portfolio_es_limit_exceeded" in result.rejection_reasons


def test_risk_gate_rejects_stale_market_data_and_heartbeat_reduce_only():
    stale_data = approve(
        context_data=context(data_timestamp=NOW - timedelta(seconds=301))
    )
    missing_heartbeat = approve(
        context_data=context(heartbeat_timestamp=None)
    )
    stale_heartbeat = approve(
        context_data=context(heartbeat_timestamp=NOW - timedelta(seconds=301))
    )

    assert not stale_data.approved
    assert stale_data.mode is RiskMode.REDUCE_ONLY
    assert stale_data.rejection_reasons == ("market_data_stale",)
    assert not missing_heartbeat.approved
    assert missing_heartbeat.mode is RiskMode.REDUCE_ONLY
    assert "heartbeat_missing" in missing_heartbeat.rejection_reasons
    assert not stale_heartbeat.approved
    assert stale_heartbeat.mode is RiskMode.REDUCE_ONLY
    assert "heartbeat_stale" in stale_heartbeat.rejection_reasons


def test_drawdown_tier_reduces_size_but_maximum_drawdown_vetoes():
    risk_gate = gate()
    tiered = approve(
        risk_gate,
        context_data=context(equity=97_500, peak_equity=100_000),
    )
    baseline = approve(risk_gate, decision_id="baseline")

    assert tiered.approved and baseline.approved
    assert tiered.units == pytest.approx(baseline.units * 0.975 * 0.5, abs=0.02)
    assert not approve(
        risk_gate,
        context_data=context(equity=80_000, peak_equity=100_000),
    ).approved


def test_risk_gate_rejects_malformed_trade_geometry():
    invalid_long = proposal(stop=101, target=110)

    with pytest.raises(ValueError, match="Long proposal"):
        approve(proposal_data=invalid_long)


def test_oms_rejects_unsigned_altered_and_expired_approvals():
    risk_gate = gate()
    broker = MockBroker()
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate).approval
    assert approval is not None
    try:
        with pytest.raises(InvalidApprovalError):
            oms.submit(None, now=NOW)
        with pytest.raises(InvalidApprovalError):
            oms.submit(replace(approval, units=approval.units * 100), now=NOW)
        with pytest.raises(InvalidApprovalError):
            oms.submit(approval, now=approval.expires_at)
        assert broker.place_order_calls == 0
    finally:
        oms.shutdown()


def test_oms_submits_with_server_side_protections_and_blocks_double_fire():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="one-shot").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)

        assert order.state is OrderState.NEW
        assert order.order_id == oms.order_id_for_decision("one-shot")
        assert order.server_side_protection
        assert (order.stop_loss, order.take_profit) == (95.0, 110.0)
        with pytest.raises(DuplicateDecisionError):
            oms.submit(approval, now=NOW)
        assert broker.place_order_calls == 1
        assert len(broker.list_orders()) == 1
    finally:
        oms.shutdown()


def test_oms_rehydrates_broker_orders_and_prevents_duplicate_after_restart():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    first_oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="survives-restart").approval
    assert approval is not None
    try:
        original_order = first_oms.submit(approval, now=NOW)
    finally:
        first_oms.shutdown()

    restarted_oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    try:
        reconciliation = restarted_oms.reconcile_once()

        assert original_order.order_id in {
            order.order_id for order in restarted_oms.orders
        }
        assert restarted_oms.orders[0].decision_id == "survives-restart"
        assert original_order.order_id in reconciliation.updated_order_ids
        with pytest.raises(DuplicateDecisionError):
            restarted_oms.submit(approval, now=NOW)
        assert broker.place_order_calls == 1
    finally:
        restarted_oms.shutdown()


def test_oms_tracks_pending_to_new_order_transition():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False, auto_ack=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="pending-order").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        assert order.state is OrderState.PENDING

        broker.acknowledge_order(order.order_id)
        oms.reconcile_once()
        assert oms.orders[0].state is OrderState.NEW
    finally:
        oms.shutdown()


def test_oms_cancels_broker_order_when_server_protection_is_not_confirmed():
    class UnprotectedBroker(MockBroker):
        def place_order(self, order_id, approval):
            broker_order = super().place_order(order_id, approval)
            return replace(broker_order, server_side_protection=False)

    risk_gate = gate()
    broker = UnprotectedBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="unprotected").approval
    assert approval is not None
    try:
        with pytest.raises(RuntimeError, match="server-side stop and target"):
            oms.submit(approval, now=NOW)
        assert broker.list_orders()[0].state is OrderState.CANCELED
        assert oms.orders == ()
    finally:
        oms.shutdown()


def test_oms_reconciles_partial_and_full_fills_from_broker_truth():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="fill-me").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        broker.fill_order(order.order_id, order.units / 2)

        partial = oms.reconcile_once()
        assert partial.positions_match is True
        assert not oms.reconciliation_halted
        assert oms.orders[0].state is OrderState.PARTIAL
        assert oms.positions[0].units == pytest.approx(order.units / 2)

        broker.fill_order(order.order_id, order.units / 2)
        filled = oms.reconcile_once()
        assert filled.positions_match
        assert not oms.reconciliation_halted
        assert oms.orders[0].state is OrderState.FILLED
        assert oms.positions[0].units == pytest.approx(order.units)
        assert oms.reconcile_once().positions_match
    finally:
        oms.shutdown()


def test_oms_reconciles_fill_arriving_during_position_poll():
    class FillDuringPositionPollBroker(MockBroker):
        fill_during_position_poll = False
        pending_order_id = None

        def list_positions(self):
            if self.fill_during_position_poll:
                self.fill_during_position_poll = False
                assert self.pending_order_id is not None
                order = self._orders[self.pending_order_id]
                self.fill_order(order.order_id, order.units / 2)
            return super().list_positions()

    risk_gate = gate()
    broker = FillDuringPositionPollBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="async-position-poll").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        broker.pending_order_id = order.order_id
        broker.fill_during_position_poll = True

        result = oms.reconcile_once()

        assert result.positions_match
        assert result.orders_match
        assert not result.divergences
        assert not oms.reconciliation_halted
        assert oms.orders[0].state is OrderState.PARTIAL
        assert oms.positions[0].units == pytest.approx(order.units / 2)
    finally:
        oms.shutdown()


def test_oms_rehydrates_child_partial_and_filled_orders_after_restart():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    first_oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    first_approval = approve(
        risk_gate,
        decision_id="parent:slice:0",
    ).approval
    second_approval = approve(
        risk_gate,
        decision_id="parent:slice:1",
    ).approval
    assert first_approval is not None
    assert second_approval is not None
    try:
        partial_order = first_oms.submit(first_approval, now=NOW)
        filled_order = first_oms.submit(second_approval, now=NOW)
        broker.fill_order(partial_order.order_id, partial_order.units / 2)
        broker.fill_order(filled_order.order_id, filled_order.units)
    finally:
        first_oms.shutdown()

    restarted_oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    try:
        result = restarted_oms.reconcile_once()

        assert result.positions_match
        assert result.orders_match
        assert not result.divergences
        assert not restarted_oms.reconciliation_halted
        recovered = {order.order_id: order for order in restarted_oms.orders}
        assert recovered[partial_order.order_id].state is OrderState.PARTIAL
        assert recovered[filled_order.order_id].state is OrderState.FILLED
        assert restarted_oms.positions[0].units == pytest.approx(
            partial_order.units / 2 + filled_order.units
        )
        with pytest.raises(DuplicateDecisionError):
            restarted_oms.submit(first_approval, now=NOW)
    finally:
        restarted_oms.shutdown()


def test_oms_latches_on_position_mismatch_and_requires_operator_reset():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="blocked-by-reconciliation").approval
    assert approval is not None
    try:
        broker._positions["EXTERNAL"] = BrokerPosition("EXTERNAL", "long", 1.0)
        result = oms.reconcile_once()

        assert not result.positions_match
        assert oms.reconciliation_halted
        assert "position_snapshot_mismatch" in oms.reconciliation_halt_reason
        with pytest.raises(ReconciliationHaltedError, match="reconciliation is halted"):
            oms.submit(approval, now=NOW)
        assert broker.place_order_calls == 0

        oms.reset_reconciliation_halt(
            operator="test-operator",
            reason="verified broker position snapshot",
        )
        assert not oms.reconciliation_halted
        assert oms.reconciliation_halt_reason is None
        assert oms.last_reconciliation_reset == (
            "test-operator",
            "verified broker position snapshot",
        )
    finally:
        oms.shutdown()


def test_oms_latches_on_unmapped_broker_order():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="external-order-fixture").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        broker_order = broker._orders.pop(order.order_id)
        broker._orders["unmapped-external-order"] = replace(
            broker_order,
            order_id="unmapped-external-order",
            decision_id="not-an-oms-decision",
        )

        result = oms.reconcile_once()

        assert not result.orders_match
        assert not result.positions_match
        assert "unknown_broker_order:unmapped-external-order" in result.divergences
        assert oms.reconciliation_halted
    finally:
        oms.shutdown()


def test_oms_latches_when_reconciliation_raises():
    class FailingBroker(MockBroker):
        def list_orders(self):
            raise ConnectionError("broker unavailable")

    oms = OrderManagementSystem(gate(), FailingBroker(), auto_reconcile=False)
    try:
        with pytest.raises(ConnectionError, match="broker unavailable"):
            oms.reconcile_once()
        assert oms.reconciliation_halted
        assert "reconciliation_exception" in oms.reconciliation_halt_reason
    finally:
        oms.shutdown()


def test_oms_latches_on_unknown_broker_order_state():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="unknown-state").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        broker._orders[order.order_id] = replace(
            broker._orders[order.order_id],
            state="UNKNOWN",
        )

        with pytest.raises(RuntimeError, match="Unknown broker order state"):
            oms.reconcile_once()
        assert oms.reconciliation_halted
        assert "UNKNOWN" in oms.reconciliation_halt_reason
    finally:
        oms.shutdown()


def test_oms_latches_when_a_known_order_disappears_from_broker_truth():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="missing-order").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        broker._orders.pop(order.order_id)

        result = oms.reconcile_once()

        assert not result.orders_match
        assert "local_order_missing_at_broker" in result.divergences[0]
        assert oms.reconciliation_halted
    finally:
        oms.shutdown()


def test_global_kill_switch_cancels_orders_flattens_positions_and_stays_latched():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    approval = approve(risk_gate, decision_id="kill-me").approval
    assert approval is not None
    try:
        order = oms.submit(approval, now=NOW)
        broker.fill_order(order.order_id, order.units / 2)

        result = oms.global_kill_switch()

        assert oms.kill_switch_active
        assert result.canceled_order_ids == (order.order_id,)
        assert len(result.flattened_positions) == 1
        assert broker.list_positions() == ()
        assert oms.positions == ()
        assert broker.list_orders()[0].state is OrderState.CANCELED
        with pytest.raises(InvalidApprovalError, match="kill switch"):
            oms.submit(
                approve(risk_gate, decision_id="after-kill").approval,
                now=NOW,
            )
    finally:
        oms.shutdown()


def test_mock_broker_supports_rejected_and_canceled_states():
    risk_gate = gate()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    first_approval = approve(risk_gate, decision_id="cancel-me").approval
    second_approval = approve(risk_gate, decision_id="reject-me").approval
    assert first_approval is not None and second_approval is not None
    try:
        first = oms.submit(first_approval, now=NOW)
        second = oms.submit(second_approval, now=NOW)
        broker.cancel_order(first.order_id)
        broker.reject_order(second.order_id)
        oms.reconcile_once()

        assert {order.state for order in oms.orders} == {
            OrderState.CANCELED,
            OrderState.REJECTED,
        }
    finally:
        oms.shutdown()
