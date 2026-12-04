from datetime import datetime, timezone
import importlib
import json
import threading

import pandas as pd
import pytest

from run_paper_soak import (
    PaperSoakSupervisor,
    _arguments,
    _load_cycle_provider,
    _load_risk_secret,
    main,
)
from services.agents.trigger_agent import TradeProposal
from services.audit.audit_service import AuditService
from services.execution.oms import (
    BrokerPosition,
    InvalidApprovalError,
    MockBroker,
    OrderManagementSystem,
)
from services.execution.exit_supervisor import ExitSupervisor
from services.instruments import InstrumentSpec, register_replay_instrument
from services.replay.replay_runner import get_soak_cycle_provider
from services.risk.risk_gate import RiskContext, RiskGate, RiskLimits
from services.tca import TCATracker


SECRET = b"paper-soak-risk-secret-longer-than-32-bytes"
TEST_SPEC = InstrumentSpec(
    symbol="SOAK-TEST",
    asset_class="FX",
    tick_size=0.01,
    lot_step=0.01,
    min_lot=0.01,
    max_lot=10_000.0,
    max_notional_usd=1_000_000_000.0,
)
TEST_INSTRUMENTS = register_replay_instrument(TEST_SPEC)


def _gate_and_oms(*, auto_fill=True):
    gate = RiskGate(
        SECRET,
        instrument_specs=TEST_INSTRUMENTS,
        limits=RiskLimits(
            min_risk_pct=0.001,
            max_risk_pct=0.01,
            max_var_pct_equity=0.5,
            max_es_pct_equity=0.75,
        ),
    )
    broker = MockBroker(auto_fill=auto_fill)
    oms = OrderManagementSystem(gate, broker, auto_reconcile=False)
    return gate, broker, oms


def _approval(gate, *, decision_id="ops-kill-test"):
    now = datetime.now(timezone.utc)
    result = gate.evaluate(
        TradeProposal(
            side="long",
            entry_zone=(100.0, 100.0),
            invalidation_level=99.0,
            target_level=102.0,
            risk_reward_ratio=2.0,
        ),
        RiskContext(
            equity=100_000.0,
            daily_pnl=0.0,
            peak_equity=100_000.0,
            open_positions=0,
            orders_last_minute=0,
            reference_price=100.0,
            now=now,
            portfolio_returns=(-0.001, -0.0005, 0.0, 0.0005, 0.001),
            data_timestamp=now,
            heartbeat_timestamp=now,
        ),
        decision_id=decision_id,
        symbol="SOAK-TEST",
        risk_pct=0.0025,
        contract_value=1.0,
        max_slippage=0.25,
    )
    assert result.approved and result.approval is not None
    return result.approval, now


def _cycle_provider_factory(oms, gate):
    def run_cycle(*, cycle, exit_supervisor, tca_tracker):
        approval, now = _approval(gate, decision_id=f"soak-cycle-{cycle}")
        order = oms.submit(approval, now=now)
        position = exit_supervisor.open_position(
            side=order.side,
            entry_price=order.average_fill_price,
            units=order.filled_units,
            stop_price=order.stop_loss,
            target_price=order.take_profit,
            instrument_spec=TEST_SPEC,
        )
        bar = pd.Series(
            {"open": 100.0, "high": 100.2, "low": 99.8, "close": 100.1}
        )
        exits = exit_supervisor.on_bar(
            position,
            bar,
            recent_bars=pd.DataFrame([bar]),
        )
        assert exits and exits[-1].is_final
        broker_position = next(
            item for item in oms.positions if item.symbol == "SOAK-TEST"
        )
        oms.flatten_position(broker_position)
        tca_tracker.record(
            symbol="SOAK-TEST",
            decision_id=approval.decision_id,
            side=order.side,
            decision_price=100.0,
            arrival_price=100.0,
            target_qty=order.units,
            filled_qty=order.filled_units,
            avg_fill_price=order.average_fill_price,
            explicit_fees=0.01,
            end_of_window_price=100.2,
            post_fill_closes=(100.1, 100.2, 100.15, 100.3, 100.25, 100.4),
        )
        return {
            "strategy_status": "active",
            "regime_label": "CALM",
            "permutation_entropy": 0.2,
            "recent_signal_rejections": [],
            "exit_reason": exits[-1].reason,
        }

    return run_cycle


def test_bounded_soak_runs_risk_oms_exit_tca_watchdog_and_publishes_state(tmp_path):
    gate, broker, oms = _gate_and_oms()
    state_path = tmp_path / "paper_soak_state.json"
    audit_path = tmp_path / "paper_soak_audit.jsonl"
    audit = AuditService(audit_path)
    runner = PaperSoakSupervisor(
        oms=oms,
        risk_gate=gate,
        audit_service=audit,
        symbols=("SOAK-TEST",),
        cycle_runner=_cycle_provider_factory(oms, gate),
        max_cycles=3,
        poll_seconds=0.001,
        state_file=state_path,
        kill_switch_file=tmp_path / "KILL_SWITCH.flag",
        exit_supervisor=ExitSupervisor(max_hold_bars=1),
    )
    try:
        state = runner.run()

        assert state_path.is_file()
        persisted = json.loads(state_path.read_text(encoding="utf-8"))
        assert persisted == state
        assert state["cycle"] == 3
        assert state["status"] == "active"
        assert state["system_health"]["watchdog"]["status"] == "healthy"
        assert state["system_health"]["reconciliation_halted"] is False
        assert state["system_health"]["limits_digest"] == gate.limits_digest
        assert state["system_health"]["audit_chain_verified"] is True
        assert state["market_alpha"]["regime_label"] == "CALM"
        assert state["tca_metrics"]["trade_count"] == 3
        assert state["tca_metrics"]["total_is_usd"] > 0
        assert not state["positions"]
        assert not state["unknown_orders"]
        assert broker.place_order_calls == 3
        assert sum(
            event.event_type == "tca_recorded" for event in audit.events
        ) == 3
        assert AuditService(audit_path).verify_chain()
        assert not list(tmp_path.glob(".paper_soak_state.json.*.tmp"))
    finally:
        runner.watchdog.stop(timeout=2)
        oms.shutdown()


def test_historical_mock_provider_loops_and_publishes_bar_telemetry(tmp_path):
    gate, broker, oms = _gate_and_oms()
    audit_path = tmp_path / "mock-provider-audit.jsonl"
    audit = AuditService(audit_path)
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2024-01-01",
                periods=3,
                freq="min",
                tz="UTC",
            ),
            "open": [100.0, 100.1, 100.2],
            "high": [100.2, 100.3, 100.4],
            "low": [99.9, 100.0, 100.1],
            "close": [100.1, 100.2, 100.3],
            "volume": [1000, 1100, 1200],
        }
    )
    provider = get_soak_cycle_provider(
        oms=oms,
        risk_gate=gate,
        audit_service=audit,
        symbols=("SOAK-TEST",),
        data_source=bars,
        seed=17,
        pred_len=4,
    )
    runner = PaperSoakSupervisor(
        oms=oms,
        risk_gate=gate,
        audit_service=audit,
        symbols=("SOAK-TEST",),
        cycle_runner=provider,
        max_cycles=10,
        poll_seconds=0.001,
        state_file=tmp_path / "paper_soak_state.json",
        kill_switch_file=tmp_path / "KILL_SWITCH.flag",
        exit_supervisor=ExitSupervisor(max_hold_bars=4),
    )
    try:
        state = runner.run()

        assert state["cycle"] == 10
        assert state["status"] == "historical_mock_data_only"
        assert state["market_bar"]["symbol"] == "SOAK-TEST"
        assert state["market_bar"]["timestamp"] == bars["timestamp"].iloc[0].isoformat()
        assert state["market_bar"]["open"] == 100.0
        assert state["market_bar"]["high"] == 100.2
        assert state["market_bar"]["low"] == 99.9
        assert state["market_bar"]["close"] == 100.1
        assert state["market_bar"]["volume"] == 1000.0
        assert state["market_alpha"]["pred_len"] == 4
        assert state["market_alpha"]["alpha_forecast"] is None
        assert state["market_alpha"]["recent_signal_rejections"] == [
            "no_alpha_forecast_configured"
        ]
        assert state["system_health"]["audit_chain_verified"] is True
        assert broker.place_order_calls == 0
        last_cycle = [
            event for event in audit.events
            if event.event_type == "paper_soak_cycle"
        ][-1]
        assert last_cycle.payload["market_bar"] == state["market_bar"]
        assert AuditService(audit_path).verify_chain()
    finally:
        runner.watchdog.stop(timeout=2)
        oms.shutdown()


def test_standard_provider_factory_loads_through_paper_soak_plugin_path(tmp_path):
    gate = RiskGate(SECRET)
    oms = OrderManagementSystem(
        gate,
        MockBroker(auto_fill=False),
        auto_reconcile=False,
    )
    audit = AuditService(tmp_path / "factory-audit.jsonl")
    try:
        provider = _load_cycle_provider(
            "services.replay.replay_runner:get_soak_cycle_provider",
            oms=oms,
            risk_gate=gate,
            audit_service=audit,
            symbols=("XAU/USD", "EUR/USD"),
        )

        assert provider is not None
        result = provider(
            cycle=1,
            exit_supervisor=ExitSupervisor(max_hold_bars=10),
            tca_tracker=TCATracker(),
        )
        assert result["symbol"] == "XAU/USD"
        assert result["data_source"]
        assert result["timestamp"]
        assert {"open", "high", "low", "close", "volume"} <= result.keys()
        assert result["pred_len"] == 1
        assert result["alpha_forecast"] is None
    finally:
        oms.shutdown()


def test_existing_kill_flag_fires_before_any_cycle_and_blocks_entries(tmp_path):
    gate, broker, oms = _gate_and_oms()
    audit = AuditService(tmp_path / "kill-audit.jsonl")
    kill_file = tmp_path / "KILL_SWITCH.flag"
    kill_file.write_text("operator requested\n", encoding="utf-8")
    callback_calls = []
    runner = PaperSoakSupervisor(
        oms=oms,
        risk_gate=gate,
        audit_service=audit,
        symbols=("SOAK-TEST",),
        cycle_runner=lambda **kwargs: callback_calls.append(kwargs),
        max_cycles=1,
        state_file=tmp_path / "state.json",
        kill_switch_file=kill_file,
    )
    try:
        state = runner.run()
        assert oms.kill_switch_active
        assert oms.kill_switch_reason == "operator_kill_switch_file"
        assert callback_calls == []
        assert broker.place_order_calls == 0
        assert state["system_health"]["kill_switch_active"] is True
        approval, now = _approval(gate)
        with pytest.raises(InvalidApprovalError, match="kill switch is active"):
            oms.submit(approval, now=now)
    finally:
        runner.watchdog.stop(timeout=2)
        oms.shutdown()


def test_kill_file_created_during_cycle_is_observed_before_next_entry(tmp_path):
    gate, broker, oms = _gate_and_oms()
    kill_file = tmp_path / "KILL_SWITCH.flag"
    entered_cycle = threading.Event()
    submit_blocked = threading.Event()

    def cycle_runner(*, cycle, **kwargs):
        approval, now = _approval(gate, decision_id=f"monitor-cycle-{cycle}")
        entered_cycle.set()
        if not oms.kill_switch_active:
            assert _wait_for(lambda: oms.kill_switch_active)
        try:
            oms.submit(approval, now=now)
        except InvalidApprovalError:
            submit_blocked.set()
        return {"strategy_status": "active", "recent_signal_rejections": []}

    runner = PaperSoakSupervisor(
        oms=oms,
        risk_gate=gate,
        audit_service=AuditService(tmp_path / "monitor-audit.jsonl"),
        symbols=("SOAK-TEST",),
        cycle_runner=cycle_runner,
        max_cycles=1,
        poll_seconds=10.0,
        state_file=tmp_path / "state.json",
        kill_switch_file=kill_file,
    )
    run_thread = threading.Thread(target=runner.run)
    run_thread.start()
    try:
        assert entered_cycle.wait(2.0)
        kill_file.write_text("external operator request\n", encoding="utf-8")
        run_thread.join(timeout=5.0)
        assert not run_thread.is_alive()
        assert oms.kill_switch_active
        assert submit_blocked.is_set()
        assert broker.place_order_calls == 0
    finally:
        runner.stop()
        run_thread.join(timeout=1.0)
        runner.watchdog.stop(timeout=2)
        oms.shutdown()


def test_webui_kill_action_writes_flag_and_halts_attached_oms_immediately(tmp_path):
    webui = importlib.import_module("webui.app")
    assert webui.LOOPBACK_HOST == "127.0.0.1"
    assert webui.app.debug is False
    gate, broker, oms = _gate_and_oms()
    audit = AuditService(tmp_path / "web-audit.jsonl")
    kill_file = tmp_path / "web-KILL_SWITCH.flag"
    supervisor = PaperSoakSupervisor(
        oms=oms,
        risk_gate=gate,
        audit_service=audit,
        symbols=("SOAK-TEST",),
        max_cycles=1,
        state_file=tmp_path / "state.json",
        kill_switch_file=kill_file,
    )
    webui.configure_ops_runtime(
        oms=oms,
        supervisor=supervisor,
        audit_service=audit,
        risk_gate=gate,
        state_file=tmp_path / "state.json",
        kill_switch_file=kill_file,
    )
    try:
        client = webui.app.test_client()
        response = client.post(
            "/api/ops/kill-switch",
            json={"operator": "unit-test-operator"},
        )
        assert response.status_code == 200
        assert response.json["success"] is True
        assert kill_file.is_file()
        assert oms.kill_switch_active
        approval, now = _approval(gate)
        with pytest.raises(InvalidApprovalError, match="kill switch is active"):
            oms.submit(approval, now=now)

        health = client.get("/api/ops/health")
        assert health.status_code == 200
        assert health.json["system_health"]["kill_switch_active"] is True
        assert client.get("/ops").status_code == 200
    finally:
        supervisor.watchdog.stop(timeout=2)
        oms.shutdown()
        webui.configure_ops_runtime()
        webui.app.config["OPS_STATE_FILE"] = (
            webui.PROJECT_ROOT / "logs" / "paper_soak_state.json"
        )
        webui.app.config["OPS_KILL_SWITCH_FILE"] = (
            webui.PROJECT_ROOT / "logs" / "KILL_SWITCH.flag"
        )


def test_reconciliation_reset_requires_local_guard_and_clean_broker_truth(
    tmp_path,
    monkeypatch,
):
    webui = importlib.import_module("webui.app")
    monkeypatch.delenv("KRONOS_OPS_CONTROL_TOKEN", raising=False)
    gate, _, oms = _gate_and_oms()
    audit = AuditService()
    webui.configure_ops_runtime(
        oms=oms,
        audit_service=audit,
        risk_gate=gate,
        kill_switch_file=tmp_path / "KILL_SWITCH.flag",
    )
    client = webui.app.test_client()
    try:
        response = client.post(
            "/api/ops/reconciliation/reset",
            json={"operator": "operator", "reason": "checked broker state"},
        )
        assert response.status_code == 409
        assert "No reconciliation halt" in response.json["error"]
        rejected_origin = client.post(
            "/api/ops/kill-switch",
            json={"operator": "external"},
            headers={"Origin": "https://example.invalid"},
        )
        assert rejected_origin.status_code == 403
    finally:
        oms.shutdown()
        webui.configure_ops_runtime()
        webui.app.config["OPS_KILL_SWITCH_FILE"] = (
            webui.PROJECT_ROOT / "logs" / "KILL_SWITCH.flag"
        )


def test_webui_reconciliation_reset_requires_latched_halt_and_clean_sync(
    tmp_path,
    monkeypatch,
):
    webui = importlib.import_module("webui.app")
    monkeypatch.delenv("KRONOS_OPS_CONTROL_TOKEN", raising=False)
    gate = RiskGate(SECRET, instrument_specs=TEST_INSTRUMENTS)

    class BrokerWithConsistentPosition(MockBroker):
        def list_positions(self):
            return (BrokerPosition("SOAK-TEST", "long", 1.0),)

    oms = OrderManagementSystem(
        gate,
        BrokerWithConsistentPosition(),
        auto_reconcile=False,
    )
    assert oms.reconcile_once().divergences
    assert oms.reconciliation_halted
    webui.configure_ops_runtime(
        oms=oms,
        state_file=tmp_path / "state.json",
        kill_switch_file=tmp_path / "KILL_SWITCH.flag",
    )
    try:
        response = webui.app.test_client().post(
            "/api/ops/reconciliation/reset",
            json={"operator": "desk-operator", "reason": "verified broker snapshot"},
        )
        assert response.status_code == 200
        assert response.json["reconciliation_halted"] is False
        assert oms.last_reconciliation_reset == (
            "desk-operator",
            "verified broker snapshot",
        )
    finally:
        oms.shutdown()
        webui.configure_ops_runtime()
        webui.app.config["OPS_STATE_FILE"] = (
            webui.PROJECT_ROOT / "logs" / "paper_soak_state.json"
        )
        webui.app.config["OPS_KILL_SWITCH_FILE"] = (
            webui.PROJECT_ROOT / "logs" / "KILL_SWITCH.flag"
        )


def test_cli_defaults_and_missing_hmac_key_fail_closed(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("KRONOS_RISK_HMAC_KEY", raising=False)
    args = _arguments([])
    assert args.broker == "mock"
    assert args.symbols == "XAU/USD,EUR/USD"
    assert args.max_cycles == 0
    assert args.poll_seconds == 5.0
    with pytest.raises(ValueError, match="--allow-ephemeral-key"):
        _load_risk_secret()
    assert len(_load_risk_secret(allow_ephemeral_key=True)) == 32

    result = main(
        [
            "--max-cycles",
            "1",
            "--state-file",
            str(tmp_path / "state.json"),
            "--kill-switch-file",
            str(tmp_path / "KILL_SWITCH.flag"),
            "--audit-file",
            str(tmp_path / "audit.jsonl"),
        ]
    )
    assert result == 1
    assert "KRONOS_RISK_HMAC_KEY is required" in capsys.readouterr().err


def _wait_for(predicate, *, timeout=2.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()
