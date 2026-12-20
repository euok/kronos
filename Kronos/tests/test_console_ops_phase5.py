from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from console.api.app import AUTH_TOKEN_ENV, RISK_SECRET_ENV, create_app
from services.agents.trigger_agent import TradeProposal
from services.audit.audit_service import AuditService
from services.execution.oms import InvalidApprovalError, MockBroker, OrderManagementSystem, OrderState
from services.risk.risk_gate import RiskContext, RiskGate


TOKEN = "phase-five-console-auth-token-with-at-least-thirty-two-bytes"
RISK_KEY = b"phase-five-paper-risk-hmac-key-with-32-bytes-minimum"


@pytest.fixture
def ops_console(tmp_path, monkeypatch):
    monkeypatch.setenv(AUTH_TOKEN_ENV, TOKEN)
    monkeypatch.setenv(RISK_SECRET_ENV, RISK_KEY.decode("utf-8"))
    application = create_app(
        token=TOKEN,
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    with TestClient(application) as client:
        verified = client.post("/api/auth/verify", json={"token": TOKEN})
        assert verified.status_code == 200
        yield client, application, {
            "Authorization": f"Bearer {TOKEN}",
            "X-CSRF-Token": verified.json()["csrf_token"],
        }


def _active_oms():
    risk_gate = RiskGate(RISK_KEY, minimum_history=2)
    broker = MockBroker(auto_fill=False)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    now = datetime.now(timezone.utc)
    context = RiskContext(
        equity=100_000,
        daily_pnl=0,
        peak_equity=100_000,
        open_positions=0,
        orders_last_minute=0,
        reference_price=2000,
        now=now,
        portfolio_returns=(-0.001, -0.0005, 0, 0.0005, 0.001),
        data_timestamp=now,
        heartbeat_timestamp=now,
    )
    result = risk_gate.evaluate(
        TradeProposal(
            side="long",
            entry_zone=(2000, 2000),
            invalidation_level=1990,
            target_level=2020,
            risk_reward_ratio=2,
        ),
        context,
        decision_id="phase-five-kill-test",
        symbol="XAU/USD",
        risk_pct=0.0025,
        contract_value=1,
        max_slippage=0.25,
    )
    assert result.approved and result.approval is not None
    order = oms.submit(result.approval, now=now)
    broker.fill_order(order.order_id, order.units / 2)
    oms.reconcile_once()
    return oms, risk_gate, now


def test_risk_limits_require_proposal_reason_and_audit_confirmation(ops_console):
    client, application, headers = ops_console
    limits_response = client.get("/api/risk/limits", headers=headers)
    assert limits_response.status_code == 200
    current = limits_response.json()
    proposed_limits = dict(current["limits"])
    proposed_limits["max_open_positions"] += 1
    body = {
        "limits": proposed_limits,
        "expected_limits_digest": current["limits_digest"],
    }

    assert client.post("/api/risk/limits/propose", json=body, headers={
        "Authorization": headers["Authorization"],
    }).status_code == 403
    proposed = client.post("/api/risk/limits/propose", json=body, headers=headers)
    assert proposed.status_code == 200
    proposal_id = proposed.json()["proposal_id"]

    assert client.post(
        "/api/risk/limits/confirm",
        json={"proposal_id": proposal_id, "reason": "too short"},
        headers=headers,
    ).status_code == 422
    confirmed = client.post(
        "/api/risk/limits/confirm",
        json={
            "proposal_id": proposal_id,
            "reason": "Approved after reviewed paper replay exposure limits",
        },
        headers=headers,
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["limits"]["max_open_positions"] == proposed_limits["max_open_positions"]
    assert len(confirmed.json()["audit_event_id"]) == 64
    assert client.get("/api/risk/limits", headers=headers).json()["limits"]["max_open_positions"] == proposed_limits["max_open_positions"]

    audit = client.get(
        "/api/audit/events",
        params={"component": "A6", "event_type": "risk_limits_confirmed"},
        headers=headers,
    )
    assert audit.status_code == 200
    assert audit.json()["total"] == 1
    assert audit.json()["events"][0]["event_hash"] == confirmed.json()["audit_event_id"]
    assert audit.json()["events"][0]["payload"]["reason"] == "Approved after reviewed paper replay exposure limits"
    assert application.state.control_plane.audit.verify_chain()


def test_limit_changes_are_rejected_during_active_oms_run(ops_console):
    client, application, headers = ops_console
    oms, _, _ = _active_oms()
    control_plane = application.state.control_plane
    control_plane.register_oms("active-paper-run", oms)
    try:
        current = client.get("/api/risk/limits", headers=headers).json()
        proposed_limits = dict(current["limits"])
        proposed_limits["max_open_positions"] += 1
        response = client.post(
            "/api/risk/limits/propose",
            json={
                "limits": proposed_limits,
                "expected_limits_digest": current["limits_digest"],
            },
            headers=headers,
        )
        assert response.status_code == 409
        assert "active" in response.json()["detail"]
    finally:
        control_plane.unregister_oms("active-paper-run")
        oms.shutdown()


def test_audit_search_and_verify_report_exact_broken_link(ops_console):
    client, application, headers = ops_console
    control_path = application.state.control_plane.audit_path
    application.state.control_plane.audit.record(
        "A6",
        "audit_search_fixture",
        {"message": "targeted audit phrase"},
        run_id="console-control-plane",
    )
    found = client.get(
        "/api/audit/events",
        params={"q": "targeted audit phrase", "offset": 0, "limit": 1},
        headers=headers,
    )
    assert found.status_code == 200
    assert found.json()["total"] == 1
    assert found.json()["events"][0]["sequence"] == 1
    assert len(found.json()["events"][0]["event_hash"]) == 64

    verified = client.post(
        "/api/audit/verify",
        json={"run_id": "console-control-plane"},
        headers=headers,
    )
    assert verified.status_code == 200
    assert verified.json()["verified"] is True

    control_path.write_text(
        control_path.read_text(encoding="utf-8").replace(
            '"event_type":"audit_search_fixture"',
            '"event_type":"altered_event"',
        ),
        encoding="utf-8",
    )
    broken = client.post(
        "/api/audit/verify",
        json={"run_id": "console-control-plane"},
        headers=headers,
    )
    assert broken.status_code == 200
    assert broken.json()["verified"] is False
    assert broken.json()["files"][0]["first_broken_line"] == 1
    events = client.get("/api/audit/events", headers=headers)
    assert any(event["source_status"] == "broken" for event in events.json()["events"]), events.json()


def test_audit_events_cache_reuses_verified_prefix_and_refreshes_appends(
    ops_console,
    monkeypatch,
):
    client, application, headers = ops_console
    verify_load_count = 0
    original_load = AuditService._load_and_verify

    def count_loads(audit_service):
        nonlocal verify_load_count
        verify_load_count += 1
        return original_load(audit_service)

    monkeypatch.setattr(AuditService, "_load_and_verify", count_loads)

    first = client.get("/api/audit/events", headers=headers)
    second = client.get("/api/audit/events", headers=headers)
    assert first.status_code == second.status_code == 200
    assert verify_load_count == 1

    application.state.control_plane.audit.record(
        "A6",
        "incremental_cache_fixture",
        {"message": "appended audit event"},
        run_id="console-control-plane",
    )
    refreshed = client.get("/api/audit/events", headers=headers)
    assert refreshed.status_code == 200
    assert refreshed.json()["total"] == 1
    assert refreshed.json()["events"][0]["event_type"] == (
        "incremental_cache_fixture"
    )
    assert verify_load_count == 1


def test_kill_switch_cancels_orders_flattens_positions_and_blocks_replays(ops_console):
    client, application, headers = ops_console
    oms, risk_gate, now = _active_oms()
    control_plane = application.state.control_plane
    control_plane.register_oms("active-paper-run", oms)
    try:
        assert client.post(
            "/api/oms/kill-switch",
            json={"reason": "operator emergency stop"},
            headers={"Authorization": headers["Authorization"]},
        ).status_code == 403
        response = client.post(
            "/api/oms/kill-switch",
            json={"reason": "operator emergency stop"},
            headers=headers,
        )
        assert response.status_code == 200
        result = response.json()
        assert result["armed"] is True
        assert result["active_oms_count"] == 1
        assert result["canceled_order_ids"] == [oms.orders[0].order_id]
        assert len(result["flattened_positions"]) == 1
        assert result["audit_event_id"]
        assert oms.kill_switch_active
        assert oms.broker.list_positions() == ()
        assert oms.broker.list_orders()[0].state is OrderState.CANCELED
        health = client.get("/api/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["kill_switch_status"] == "armed"

        assert client.post(
            "/api/jobs/replay",
            json={"data_file": "missing.csv"},
            headers=headers,
        ).status_code == 423
        new_approval = risk_gate.evaluate(
            TradeProposal(
                side="long",
                entry_zone=(2000, 2000),
                invalidation_level=1990,
                target_level=2020,
                risk_reward_ratio=2,
            ),
            RiskContext(
                equity=100_000,
                daily_pnl=0,
                peak_equity=100_000,
                open_positions=0,
                orders_last_minute=0,
                reference_price=2000,
                now=now,
                portfolio_returns=(-0.001, -0.0005, 0, 0.0005, 0.001),
                data_timestamp=now,
                heartbeat_timestamp=now,
            ),
            decision_id="after-global-kill",
            symbol="XAU/USD",
            risk_pct=0.0025,
            contract_value=1,
            max_slippage=0.25,
        )
        with pytest.raises(InvalidApprovalError, match="kill switch"):
            oms.submit(new_approval.approval, now=now)
    finally:
        control_plane.unregister_oms("active-paper-run")
        oms.shutdown()
