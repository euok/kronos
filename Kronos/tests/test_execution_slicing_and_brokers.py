import hashlib
import hmac
import json
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

import pytest

from services.agents.trigger_agent import TradeProposal
from services.audit.audit_service import AuditService
from services.execution.brokers import (
    BinanceTestnetBrokerAdapter,
    OandaPracticeBrokerAdapter,
)
from services.execution.execution_slicer import (
    ConductSurveillanceGuard,
    ConductViolationError,
    EscalationStage,
    ExecutionSlicer,
)
from services.execution.oms import (
    BrokerRequestRejectedError,
    BrokerSubmissionUnknownError,
    MockBroker,
    OrderManagementSystem,
    OrderState,
)
from services.execution.watchdog import DeadManWatchdog
from services.instruments import DEFAULT_INSTRUMENTS, InstrumentSpec, price_is_tick_aligned
from services.risk.risk_gate import RiskApproval, RiskContext, RiskGate


SECRET = b"unit-test-risk-key-with-at-least-32-bytes"


def make_approval(
    symbol="EUR/USD",
    *,
    entry=1.1,
    stop=1.09,
    target=1.12,
    decision_id="sandbox-order",
):
    now = datetime.now(timezone.utc)
    risk_gate = RiskGate(SECRET, minimum_history=2)
    result = risk_gate.evaluate(
        TradeProposal(
            side="long",
            entry_zone=(entry, entry),
            invalidation_level=stop,
            target_level=target,
            risk_reward_ratio=2.0,
        ),
        RiskContext(
            equity=100_000.0,
            daily_pnl=0.0,
            peak_equity=100_000.0,
            open_positions=0,
            orders_last_minute=0,
            reference_price=entry,
            now=now,
            portfolio_returns=(0.0, 0.0),
            data_timestamp=now,
            heartbeat_timestamp=now,
        ),
        decision_id=decision_id,
        symbol=symbol,
        risk_pct=0.0025,
        contract_value=1.0,
        max_slippage=1.0,
    )
    assert result.approved and result.approval is not None
    return risk_gate, now, result.approval


def make_slicer_parent(*, units=100.0, symbol="TEST", decision_id="slice-parent"):
    return RiskApproval(
        decision_id=decision_id,
        symbol=symbol,
        side="long",
        units=units,
        entry_price=100.0,
        stop=95.0,
        target=110.0,
        collar_min_price=99.0,
        collar_max_price=101.0,
        expires_at=datetime.now(timezone.utc),
        max_slippage=10.0,
        signature="signed-by-risk-gate",
    )


def test_slicer_is_seeded_quantized_and_clamps_every_ladder_stage():
    spec = InstrumentSpec(
        symbol="TEST",
        asset_class="FX",
        tick_size=0.01,
        lot_step=0.1,
        min_lot=0.1,
        max_lot=100.0,
        max_notional_usd=1_000_000.0,
    )
    parent = make_slicer_parent()
    first = ExecutionSlicer(seed=71, min_delay_ms=10, max_delay_ms=30).slice_order(
        parent,
        spec,
        child_count=5,
        touch_price=500.0,
    )
    repeated = ExecutionSlicer(seed=71, min_delay_ms=10, max_delay_ms=30).slice_order(
        parent,
        spec,
        child_count=5,
        touch_price=500.0,
    )

    assert first == repeated
    assert sum(child.units for child in first) == pytest.approx(parent.units)
    assert len({child.units for child in first}) > 1
    assert all(
        Decimal(str(child.units)) % spec.lot_step == 0
        for child in first
    )
    assert first[0].delay_ms == 0
    assert all(10 <= child.delay_ms <= 30 for child in first[1:])
    for child in first:
        assert 16.0 <= child.units <= 24.0
        assert child.stage is EscalationStage.PASSIVE_TOUCH
        assert child.advance().stage is EscalationStage.MID_PEG
        assert (
            child.advance()
            .advance()
            .stage
            is EscalationStage.COLLARED_AGGRESSIVE
        )
        assert all(99.0 <= price <= 101.0 for price in child.ladder_prices)
        assert all(price_is_tick_aligned(price, spec) for price in child.ladder_prices)
        assert child.ladder_prices[-1] == 101.0


def test_slicer_rejects_parent_quantity_that_cannot_form_valid_child_lots():
    spec = InstrumentSpec(
        symbol="TEST",
        asset_class="FX",
        tick_size=0.01,
        lot_step=1.0,
        min_lot=1.0,
        max_lot=10.0,
        max_notional_usd=100_000.0,
    )
    parent = make_slicer_parent(units=2.0)
    with pytest.raises(ValueError, match="divided into valid child lots"):
        ExecutionSlicer(seed=1).slice_order(parent, spec, child_count=3)


def test_price_collar_is_bound_to_the_risk_approval_signature():
    risk_gate, now, approval = make_approval()
    assert risk_gate.verify_approval(approval, now=now)
    assert not risk_gate.verify_approval(
        replace(
            approval,
            collar_max_price=approval.collar_max_price + 0.00001,
        ),
        now=now,
    )


def test_conduct_guard_blocks_rapid_cancel_and_excess_cancel_to_fill_ratio():
    clock = [10.0]
    guard = ConductSurveillanceGuard(
        min_resting_lifetime_seconds=2.0,
        max_cancel_to_fill_ratio=1.0,
        monotonic=lambda: clock[0],
    )
    guard.register_order("child-1")

    with pytest.raises(ConductViolationError, match="resting_lifetime"):
        guard.authorize_cancel("child-1", now=11.0)
    guard.authorize_cancel("child-1", now=12.0)
    guard.record_cancel("child-1")
    assert guard.cancel_to_fill_ratio("child-1") == 1.0

    guard.record_fill("child-1", units=1.0)
    with pytest.raises(ConductViolationError, match="cancel_to_fill_ratio"):
        guard.authorize_cancel("child-1", now=13.0)


def test_oms_runs_conduct_guard_before_adapter_cancel():
    class CountingBroker(MockBroker):
        def __init__(self):
            super().__init__(auto_fill=False)
            self.cancel_calls = 0

        def cancel_order(self, order_id):
            self.cancel_calls += 1
            super().cancel_order(order_id)

    risk_gate, now, approval = make_approval()
    broker = CountingBroker()
    elapsed = [0.0]
    guard = ConductSurveillanceGuard(
        min_resting_lifetime_seconds=2.0,
        monotonic=lambda: elapsed[0],
    )
    oms = OrderManagementSystem(
        risk_gate,
        broker,
        auto_reconcile=False,
        conduct_guard=guard,
    )
    try:
        order = oms.submit(approval, now=now)
        with pytest.raises(ConductViolationError):
            oms.cancel_order(order.order_id, now=1.0)
        assert broker.cancel_calls == 0

        oms.cancel_order(order.order_id, now=2.0)
        assert broker.cancel_calls == 1
        assert oms.orders[0].state is OrderState.CANCELED
    finally:
        oms.shutdown()


def test_dead_man_watchdog_kills_active_orders_and_writes_a6_alert():
    risk_gate, now, approval = make_approval()
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    order = oms.submit(approval, now=now)
    audit = AuditService()
    watchdog = DeadManWatchdog(
        oms,
        audit,
        check_interval_seconds=0.01,
        timeout_seconds=0.05,
        run_id="watchdog-test",
    )
    try:
        deadline = time.monotonic() + 2.0
        while not watchdog.fired and time.monotonic() < deadline:
            threading.Event().wait(0.01)

        assert watchdog.fired
        assert watchdog.thread is not None and watchdog.thread.daemon
        assert oms.kill_switch_active
        assert oms.kill_switch_reason == "dead_man_heartbeat_timeout"
        assert broker.list_orders()[0].state is OrderState.CANCELED
        alert = next(
            event
            for event in audit.events
            if event.component == "A6"
            and event.event_type == "dead_man_watchdog_alert"
        )
        assert alert.payload["reason"] == "dead_man_heartbeat_timeout"
        assert alert.payload["canceled_order_ids"] == [order.order_id]
    finally:
        watchdog.stop(timeout=1.0)
        oms.shutdown()


def test_watchdog_does_not_kill_if_no_risk_is_open():
    oms = OrderManagementSystem(
        RiskGate(SECRET),
        MockBroker(),
        auto_reconcile=False,
    )
    clock = [1.0]
    watchdog = DeadManWatchdog(
        oms,
        AuditService(),
        check_interval_seconds=1.0,
        timeout_seconds=0.5,
        monotonic=lambda: clock[0],
        auto_start=False,
    )
    try:
        clock[0] = 2.0
        assert watchdog.check_once() is False
        assert not oms.kill_switch_active
    finally:
        oms.shutdown()


class RecordingTransport:
    def __init__(self, response_factory):
        self.requests = []
        self.response_factory = response_factory

    def __call__(self, request, timeout):
        self.requests.append((request, timeout))
        return self.response_factory(request)


def test_oanda_practice_adapter_formats_protected_limit_order():
    _, _, approval = make_approval()
    transport = RecordingTransport(
        lambda request: {
            "orderCreateTransaction": {"id": "9001"},
            "stopLossOrderTransaction": {"id": "9002"},
            "takeProfitOrderTransaction": {"id": "9003"},
        }
    )
    adapter = OandaPracticeBrokerAdapter(
        token="practice-token",
        account_id="account-123",
        transport=transport,
    )

    order = adapter.place_order("local-order", approval)
    request, timeout = transport.requests[0]
    body = json.loads(request.data)
    payload = body["order"]

    assert request.method == "POST"
    assert request.full_url.endswith("/v3/accounts/account-123/orders")
    assert request.get_header("Authorization") == "Bearer practice-token"
    assert timeout == 10.0
    assert payload["type"] == "LIMIT"
    assert payload["instrument"] == "EUR_USD"
    assert float(payload["units"]) == pytest.approx(approval.units)
    assert payload["stopLossOnFill"]["price"] == str(approval.stop)
    assert payload["takeProfitOnFill"]["price"] == str(approval.target)
    assert payload["clientExtensions"]["id"] == "local-order"
    assert order.server_side_protection
    assert order.state is OrderState.NEW

    xau_approval = replace(
        approval,
        symbol="XAU/USD",
        units=0.1,
        entry_price=2500.0,
        stop=2490.0,
        target=2520.0,
    )
    adapter.place_order("xau-order", xau_approval)
    xau_payload = json.loads(transport.requests[1][0].data)["order"]
    assert xau_payload["instrument"] == "XAU_USD"


def test_oanda_rejects_live_url_and_oms_treats_timeout_as_unknown_exposure():
    with pytest.raises(ValueError, match="Live broker URL rejected"):
        OandaPracticeBrokerAdapter(
            token="practice-token",
            account_id="account-123",
            base_url="https://api-fxtrade.oanda.com/v3",
        )

    risk_gate, now, approval = make_approval()

    def timed_out(request):
        if request.method == "POST":
            raise TimeoutError("read timed out")
        if request.full_url.endswith("/orders?state=ALL"):
            return {"orders": []}
        return {"positions": []}

    adapter = OandaPracticeBrokerAdapter(
        token="practice-token",
        account_id="account-123",
        transport=RecordingTransport(timed_out),
    )
    oms = OrderManagementSystem(
        risk_gate,
        adapter,
        auto_reconcile=False,
    )
    try:
        with pytest.raises(BrokerSubmissionUnknownError, match="outcome unknown"):
            oms.submit(approval, now=now)
        assert oms.orders[0].state is OrderState.UNKNOWN
        assert oms.orders[0].filled_units == approval.units
        assert oms.worst_case_exposure_units[approval.symbol] == approval.units
    finally:
        oms.shutdown()


def test_binance_testnet_uses_signed_otoco_order_and_queries_status_account(
    tmp_path,
):
    _, _, approval = make_approval(
        symbol="BTC/USDT",
        entry=60_000.0,
        stop=59_000.0,
        target=62_000.0,
    )
    approval = replace(
        approval,
        entry_price=60_000.001,
        stop=59_000.009,
        target=62_000.009,
    )
    def respond(request):
        path = urlsplit(request.full_url).path
        if request.method == "POST" and path.endswith("/v3/orderList/otoco"):
            return {
                "orderListId": 765,
                "orderReports": [
                    {
                        "clientOrderId": request_params(request)[
                            "workingClientOrderId"
                        ][0],
                        "status": "NEW",
                        "executedQty": "0",
                    },
                    {
                        "clientOrderId": request_params(request)[
                            "pendingAboveClientOrderId"
                        ][0],
                        "status": "NEW",
                    },
                    {
                        "clientOrderId": request_params(request)[
                            "pendingBelowClientOrderId"
                        ][0],
                        "status": "NEW",
                    },
                ],
            }
        if path.endswith("/v3/openOrders"):
            return []
        if path.endswith("/v3/order") and request.method == "GET":
            return {"status": "NEW", "executedQty": "0", "cummulativeQuoteQty": "0"}
        if path.endswith("/v3/account"):
            return {
                "balances": [
                    {"asset": "BTC", "free": "0.25", "locked": "0.0"}
                ]
            }
        return {}

    transport = RecordingTransport(respond)
    adapter = BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        transport=transport,
        clock_ms=lambda: 1_700_000_000_000,
        state_path=tmp_path / "binance-orders.json",
    )
    order = adapter.place_order("local-order", approval)

    assert order.server_side_protection
    assert order.state is OrderState.NEW
    request = transport.requests[0][0]
    parsed_url = urlsplit(request.full_url)
    query = parse_qs(parsed_url.query)
    unsigned = parsed_url.query.rsplit("&signature=", 1)[0]
    expected_signature = hmac.new(
        b"test-secret",
        unsigned.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert parsed_url.path.endswith("/api/v3/orderList/otoco")
    assert query["workingType"] == ["LIMIT"]
    assert query["workingSide"] == ["BUY"]
    assert query["workingPrice"] == ["60000.01"]
    assert query["pendingAboveType"] == ["TAKE_PROFIT_LIMIT"]
    assert query["pendingAbovePrice"] == ["62000"]
    assert query["pendingAboveStopPrice"] == ["62000"]
    assert query["pendingBelowType"] == ["STOP_LOSS_LIMIT"]
    assert query["pendingBelowPrice"] == ["58999.99"]
    assert query["pendingBelowStopPrice"] == ["59000"]
    assert query["signature"] == [expected_signature]
    assert request.get_header("X-mbx-apikey") == "test-key"
    assert order.entry_price == pytest.approx(60_000.01)
    assert order.take_profit == pytest.approx(62_000.0)
    assert order.stop_loss == pytest.approx(59_000.0)

    listed = adapter.list_orders()
    positions = adapter.list_positions()
    assert listed[0].state is OrderState.NEW
    assert positions[0].symbol == "BTC/USDT"
    assert positions[0].units == pytest.approx(0.25)
    assert len(transport.requests) == 4

    state = json.loads((tmp_path / "binance-orders.json").read_text(encoding="utf-8"))
    assert {"local-order", "local-orderT", "local-orderS"} <= set(
        state["known_client_order_ids"]
    )

    restarted_transport = RecordingTransport(
        lambda request: (
            [
                {
                    "clientOrderId": "local-orderT",
                    "symbol": "BTCUSDT",
                    "side": "SELL",
                    "origQty": "0.25",
                    "price": "62000",
                    "status": "NEW",
                },
                {
                    "clientOrderId": "local-orderS",
                    "symbol": "BTCUSDT",
                    "side": "SELL",
                    "origQty": "0.25",
                    "price": "58999.99",
                    "stopPrice": "59000",
                    "status": "NEW",
                },
            ]
            if urlsplit(request.full_url).path.endswith("/v3/openOrders")
            else {
                "status": "NEW",
                "executedQty": "0",
                "cummulativeQuoteQty": "0",
            }
        )
    )
    restarted_adapter = BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        transport=restarted_transport,
        clock_ms=lambda: 1_700_000_000_000,
        state_path=tmp_path / "binance-orders.json",
    )
    restarted_orders = restarted_adapter.list_orders()
    assert len(restarted_orders) == 1
    assert restarted_orders[0].order_id == "local-order"
    assert restarted_orders[0].state is OrderState.NEW


def request_params(request):
    return parse_qs(urlsplit(request.full_url).query)


def test_binance_rejects_live_url_and_unsupported_symbols():
    with pytest.raises(ValueError, match="Live broker URL rejected"):
        BinanceTestnetBrokerAdapter(
            api_key="test-key",
            secret="test-secret",
            base_url="https://api.binance.com/api",
        )
    _, _, approval = make_approval(
        symbol="EUR/USD",
        entry=1.1,
        stop=1.09,
        target=1.12,
    )
    adapter = BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        transport=RecordingTransport(lambda request: {}),
    )
    with pytest.raises(BrokerRequestRejectedError, match="does not support"):
        adapter.place_order("unsupported", approval)
    OandaPracticeBrokerAdapter(
        token="practice-token",
        account_id="account-123",
        base_url="https://api-fxtrade.oanda.com/v3",
        allow_live=True,
        transport=RecordingTransport(lambda request: {}),
    )
    BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        base_url="https://api.binance.com/api",
        allow_live=True,
        transport=RecordingTransport(lambda request: {}),
    )


def test_binance_unmapped_open_orders_remain_unknown_worst_case_exposure():
    def respond(request):
        if urlsplit(request.full_url).path.endswith("/v3/openOrders"):
            return [
                {
                    "clientOrderId": "external-order",
                    "symbol": "BTCUSDT",
                    "side": "BUY",
                    "origQty": "0.2",
                    "executedQty": "0",
                    "price": "60000",
                    "status": "NEW",
                }
            ]
        if urlsplit(request.full_url).path.endswith("/v3/account"):
            return {"balances": []}
        return {}

    adapter = BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        transport=RecordingTransport(respond),
    )
    oms = OrderManagementSystem(
        RiskGate(SECRET),
        adapter,
        auto_reconcile=False,
    )
    try:
        result = oms.reconcile_once()
        assert not result.orders_match
        assert not result.positions_match
        assert oms.orders[0].state is OrderState.UNKNOWN
        assert oms.orders[0].filled_units == 0.2
        assert oms.worst_case_exposure_units["BTC/USDT"] == 0.2
        assert oms.reconciliation_halted
    finally:
        oms.shutdown()


def test_binance_list_positions_filters_dust_and_irrelevant_assets(tmp_path):
    balances = [
        {"asset": "BTC", "free": "0.00001", "locked": "0"},
        {"asset": "ETH", "free": "2", "locked": "0"},
    ]
    adapter = BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        transport=RecordingTransport(
            lambda request: {"balances": balances}
            if urlsplit(request.full_url).path.endswith("/v3/account")
            else {}
        ),
        state_path=tmp_path / "binance-orders.json",
    )

    assert adapter.list_positions() == ()

    balances[:] = [
        {"asset": "BTC", "free": "0.25", "locked": "0.0001"},
        {"asset": "USDT", "free": "1000", "locked": "0"},
    ]
    positions = adapter.list_positions()
    assert len(positions) == 1
    assert positions[0].symbol == "BTC/USDT"
    assert positions[0].side == "long"
    assert positions[0].units == pytest.approx(0.2501)


def test_oms_counts_unknown_submission_as_full_worst_case_exposure():
    risk_gate, now, approval = make_approval()

    class AmbiguousBroker(MockBroker):
        def place_order(self, order_id, parent_approval):
            raise TimeoutError("response lost after send")

    broker = AmbiguousBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    try:
        with pytest.raises(TimeoutError, match="response lost"):
            oms.submit(approval, now=now)

        unknown = oms.orders[0]
        assert unknown.state is OrderState.UNKNOWN
        assert unknown.filled_units == approval.units
        assert oms.worst_case_exposure_units[approval.symbol] == approval.units
        assert oms.worst_case_positions[0].units == approval.units
        assert oms.reconciliation_halted
    finally:
        oms.shutdown()


def test_venue_sync_resolves_unknown_order_state_and_clears_worst_case_fill():
    risk_gate, now, approval = make_approval()

    class AcceptedButTimedOutBroker(MockBroker):
        def place_order(self, order_id, parent_approval):
            super().place_order(order_id, parent_approval)
            raise TimeoutError("acknowledgement was lost")

    broker = AcceptedButTimedOutBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    try:
        with pytest.raises(TimeoutError, match="acknowledgement was lost"):
            oms.submit(approval, now=now)

        assert oms.orders[0].state is OrderState.NEW
        assert oms.worst_case_exposure_units == {}
        assert oms.reconciliation_halted
    finally:
        oms.shutdown()


def test_binance_http_5xx_on_submission_becomes_unknown(tmp_path):
    risk_gate, now, approval = make_approval(
        symbol="BTC/USDT",
        entry=60_000.0,
        stop=59_000.0,
        target=62_000.0,
    )
    def respond(request):
        if request.method == "POST":
            return {"status": 503, "body": "temporary outage"}
        if urlsplit(request.full_url).path.endswith("/v3/account"):
            return {"balances": []}
        return {}

    adapter = BinanceTestnetBrokerAdapter(
        api_key="test-key",
        secret="test-secret",
        transport=RecordingTransport(respond),
        state_path=tmp_path / "binance-orders.json",
    )
    oms = OrderManagementSystem(risk_gate, adapter, auto_reconcile=False)
    try:
        with pytest.raises(BrokerSubmissionUnknownError, match="HTTP 503"):
            oms.submit(approval, now=now)
        assert oms.orders[0].state is OrderState.UNKNOWN
        assert oms.worst_case_exposure_units["BTC/USDT"] == approval.units
    finally:
        oms.shutdown()
