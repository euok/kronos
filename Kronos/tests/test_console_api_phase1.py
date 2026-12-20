import json
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from console.api.app import AUTH_TOKEN_ENV, RISK_SECRET_ENV, create_app
from console.api.jobs import JobManager
from console.api.openapi import generate_openapi
from console.api.storage import RunStore


CONSOLE_TOKEN = "console-test-token-that-is-at-least-thirty-two-bytes"
RISK_SECRET = "test-risk-hmac-key-with-at-least-thirty-two-bytes"


def _write_synthetic_data(path: Path, rows: int = 403) -> None:
    timestamps = pd.date_range(
        "2024-01-01",
        periods=rows,
        freq="5min",
        tz="UTC",
    )
    close = 100.0 * np.exp(np.linspace(0.0, 0.03, rows))
    open_price = np.concatenate(([close[0]], close[:-1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_price,
            "high": np.maximum(open_price, close) * 1.002,
            "low": np.minimum(open_price, close) * 0.998,
            "close": close,
            "volume": np.full(rows, 1_000.0),
        }
    ).to_csv(path, index=False)


@pytest.fixture
def console(tmp_path, monkeypatch):
    monkeypatch.setenv(AUTH_TOKEN_ENV, CONSOLE_TOKEN)
    monkeypatch.setenv(RISK_SECRET_ENV, RISK_SECRET)
    data_dir = tmp_path / "data"
    _write_synthetic_data(data_dir / "synthetic.csv")
    application = create_app(
        token=CONSOLE_TOKEN,
        runs_dir=tmp_path / "runs",
        data_dir=data_dir,
        ui_origin="http://127.0.0.1:5173",
    )
    with TestClient(application) as client:
        yield client, application


def _auth_headers(client: TestClient) -> dict[str, str]:
    response = client.post(
        "/api/auth/verify",
        json={"token": CONSOLE_TOKEN},
    )
    assert response.status_code == 200
    return {
        "Authorization": f"Bearer {CONSOLE_TOKEN}",
        "X-CSRF-Token": response.json()["csrf_token"],
    }


def _valid_replay_request() -> dict[str, object]:
    return {
        "data_file": "synthetic.csv",
        "symbol": "XAU/USD",
        "bars": 403,
        "step": 2,
        "lookback": 400,
        "risk_window": 250,
        "pred_len": 3,
        "n_paths": 4,
        "device": "cpu",
        "seed": 20261203,
        "spread_bps": 1.0,
        "commission_per_unit": 0.005,
        "risk_profile": "default",
        "forecaster_mode": "stub",
    }


def _wait_for_job(client: TestClient, headers: dict[str, str], job_id: str):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}", headers=headers)
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"completed", "failed"}:
            return job
        time.sleep(0.25)
    pytest.fail("Replay job did not reach a terminal state in time")


def test_console_api_refuses_startup_without_auth_token(tmp_path, monkeypatch):
    monkeypatch.delenv(AUTH_TOKEN_ENV, raising=False)
    application = create_app(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )

    with pytest.raises(RuntimeError, match=AUTH_TOKEN_ENV):
        with TestClient(application):
            pass


def test_auth_verification_rejects_bad_token_and_never_echoes_credentials(console):
    client, _ = console

    rejected = client.post(
        "/api/auth/verify",
        json={"token": "wrong-console-token"},
    )
    assert rejected.status_code == 401
    assert CONSOLE_TOKEN not in rejected.text
    assert RISK_SECRET not in rejected.text

    accepted = client.post(
        "/api/auth/verify",
        json={"token": CONSOLE_TOKEN},
    )
    assert accepted.status_code == 200
    assert accepted.json()["authenticated"] is True
    assert "token" not in accepted.json()
    assert RISK_SECRET not in accepted.text


def test_health_is_explicitly_paper_and_degraded_without_live_services(console):
    client, _ = console
    response = client.get("/api/health", headers=_auth_headers(client))

    assert response.status_code == 200
    health = response.json()
    assert health["mode"] == "PAPER"
    assert health["paper_mode_banner"] == "PAPER MODE"
    assert health["live_venue_access"] is False
    assert health["status"] == "degraded"
    assert health["live_data_status"] == "not_configured"
    assert health["reconciliation_status"] == "not_configured"
    assert health["replay_ready"] is True
    assert health["last_updated"]
    assert any("live_market_data_not_configured" in item for item in health["blockers"])
    assert RISK_SECRET not in response.text
    assert CONSOLE_TOKEN not in response.text


def test_replay_route_requires_auth_csrf_and_validated_configuration(console):
    client, _ = console
    body = _valid_replay_request()

    unauthenticated = client.post("/api/jobs/replay", json=body)
    assert unauthenticated.status_code == 401

    headers = {"Authorization": f"Bearer {CONSOLE_TOKEN}"}
    csrf_missing = client.post(
        "/api/jobs/replay",
        json=body,
        headers=headers,
    )
    assert csrf_missing.status_code == 403

    headers = _auth_headers(client)
    invalid_window = {**body, "bars": 10}
    rejected_window = client.post(
        "/api/jobs/replay",
        json=invalid_window,
        headers=headers,
    )
    assert rejected_window.status_code == 422

    path_traversal = {**body, "data_file": "../outside.csv"}
    rejected_path = client.post(
        "/api/jobs/replay",
        json=path_traversal,
        headers=headers,
    )
    assert rejected_path.status_code == 422


def test_replay_jobs_run_in_background_and_persist_reproducible_results(
    console,
    tmp_path,
):
    client, application = console
    headers = _auth_headers(client)
    response = client.post(
        "/api/jobs/replay",
        json=_valid_replay_request(),
        headers=headers,
    )

    assert response.status_code == 202
    queued = response.json()
    assert queued["job_id"] == queued["run_id"]
    job = _wait_for_job(client, headers, queued["job_id"])
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["result"]["bars_processed"] > 0
    assert job["result"]["run_id"] == queued["run_id"]

    run_directory = tmp_path / "runs" / queued["run_id"]
    run_record = json.loads((run_directory / "run.json").read_text(encoding="utf-8"))
    result_record = json.loads(
        (run_directory / "result.json").read_text(encoding="utf-8")
    )
    assert run_record["status"] == "completed"
    assert run_record["config"]["seed"] == 20261203
    assert len(run_record["config_digest"]) == 64
    assert run_record["model_revision"].startswith("stub-forecaster")
    assert run_record["tokenizer_revision"].startswith("stub-tokenizer")
    assert "code_git_commit" in run_record
    assert result_record["run_id"] == queued["run_id"]
    persisted_text = (run_directory / "run.json").read_text(encoding="utf-8")
    assert CONSOLE_TOKEN not in persisted_text
    assert RISK_SECRET not in persisted_text

    listed = client.get("/api/runs", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["runs"][0]["run_id"] == queued["run_id"]
    fetched = client.get(f"/api/runs/{queued['run_id']}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["result"]["bars_processed"] > 0
    assert fetched.json()["artifacts_available"] is True

    bars_response = client.get(
        f"/api/runs/{queued['run_id']}/bars?offset=2&limit=3",
        headers=headers,
    )
    assert bars_response.status_code == 200
    bars_payload = bars_response.json()
    assert bars_payload["available"] is True
    assert bars_payload["total"] == 403
    assert len(bars_payload["bars"]) == 3
    assert bars_payload["bars"][0]["timestamp"]
    assert {"open", "high", "low", "close", "volume"} <= set(
        bars_payload["bars"][0]
    )
    assert bars_payload["updated_at"]

    decisions_response = client.get(
        f"/api/runs/{queued['run_id']}/decisions?limit=2",
        headers=headers,
    )
    assert decisions_response.status_code == 200
    decisions_payload = decisions_response.json()
    assert decisions_payload["available"] is True
    assert decisions_payload["total"] > 0
    assert len(decisions_payload["decisions"]) == 1
    decision = decisions_payload["decisions"][0]
    assert decision["forecaster"]["bands"]
    assert decision["macro"]["regime_label"] in {
        "CALM",
        "ELEVATED",
        "STRESSED",
    }
    assert "efficiency_ratio" in decision["trigger"]
    assert decision["risk_gate"]["checks"] == []
    assert decision["rejection_stage"] == "trigger"
    assert decision["rejection_reasons"]
    assert '"signature":' not in decisions_response.text.lower()
    assert client.get(
        f"/api/runs/{queued['run_id']}/bars",
    ).status_code == 401

    events = client.get(
        f"/api/jobs/{queued['job_id']}/events",
        headers=headers,
    )
    assert events.status_code == 200
    assert events.headers["content-type"].startswith("text/event-stream")
    assert "event: started" in events.text
    assert "event: completed" in events.text
    assert application.state.live_venue_access is False
    assert not any(
        route.path.startswith("/api/orders")
        for route in application.routes
    )

def test_unknown_job_and_run_ids_return_not_found(console):
    client, _ = console
    headers = _auth_headers(client)
    unknown_id = "0" * 32

    assert client.get(
        f"/api/jobs/{unknown_id}",
        headers=headers,
    ).status_code == 404
    assert client.get(
        f"/api/jobs/{unknown_id}/events",
        headers=headers,
    ).status_code == 404
    assert client.get(
        f"/api/runs/{unknown_id}",
        headers=headers,
    ).status_code == 404
    assert client.get(
        f"/api/runs/{unknown_id}/bars",
        headers=headers,
    ).status_code == 404
    assert client.get(
        f"/api/runs/{unknown_id}/decisions",
        headers=headers,
    ).status_code == 404


def test_artifact_endpoints_return_explicit_unavailable_and_validate_pagination(console):
    client, application = console
    headers = _auth_headers(client)
    run_id = "1" * 32
    application.state.run_store.create(
        run_id,
        {
            "run_id": run_id,
            "status": "running",
            "updated_at": "2026-01-01T00:00:00+00:00",
        },
    )

    unavailable = client.get(
        f"/api/runs/{run_id}/decisions",
        headers=headers,
    )
    assert unavailable.status_code == 200
    assert unavailable.json()["available"] is False
    assert unavailable.json()["decisions"] == []
    assert unavailable.json()["status"] == "running"
    assert client.get(
        f"/api/runs/{run_id}/bars?limit=0",
        headers=headers,
    ).status_code == 422


def test_cors_allows_only_the_configured_loopback_ui_origin(console):
    client, _ = console
    allowed = [
        client.options(
            "/api/jobs/replay",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,x-csrf-token",
            },
        )
        for origin in ("http://127.0.0.1:5173", "http://localhost:5173")
    ]
    rejected = client.options(
        "/api/jobs/replay",
        headers={
            "Origin": "https://attacker.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,x-csrf-token",
        },
    )

    assert [
        response.headers["access-control-allow-origin"]
        for response in allowed
    ] == ["http://127.0.0.1:5173", "http://localhost:5173"]
    assert "access-control-allow-origin" not in rejected.headers


def test_cors_accepts_both_local_origins_when_localhost_is_configured(tmp_path):
    application = create_app(
        token=CONSOLE_TOKEN,
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        ui_origin="http://localhost:5173",
    )
    with TestClient(application) as client:
        for origin in ("http://127.0.0.1:5173", "http://localhost:5173"):
            response = client.options(
                "/api/jobs/replay",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert response.headers["access-control-allow-origin"] == origin


def test_job_manager_marks_persisted_active_jobs_interrupted(tmp_path):
    store = RunStore(tmp_path / "runs")
    created_at = datetime.now(timezone.utc).isoformat()
    run_ids = ("a" * 32, "b" * 32)
    for run_id, status in zip(run_ids, ("queued", "running")):
        store.create(
            run_id,
            {
                "run_id": run_id,
                "status": status,
                "created_at": created_at,
                "updated_at": created_at,
                "error_code": None,
                "result_file": None,
            },
        )

    def unexpected_replay(*_args):
        raise AssertionError("Recovered jobs must not be re-executed")

    manager = JobManager(store, unexpected_replay)
    try:
        for run_id in run_ids:
            response = manager.get(run_id)
            persisted = store.get(run_id)
            events, terminal = manager.events_after(run_id, 0)
            assert response.status == "failed"
            assert response.error_code == "interrupted_by_restart"
            assert persisted is not None
            assert persisted["status"] == "failed"
            assert persisted["error_code"] == "interrupted_by_restart"
            assert terminal is True
            assert len(events) == 1
            assert events[0].event_type == "failed"
    finally:
        manager.shutdown()


def test_replay_job_fails_closed_without_risk_hmac_key(console, monkeypatch):
    client, _ = console
    headers = _auth_headers(client)
    monkeypatch.delenv(RISK_SECRET_ENV, raising=False)

    response = client.post(
        "/api/jobs/replay",
        json=_valid_replay_request(),
        headers=headers,
    )

    assert response.status_code == 503
    assert RISK_SECRET not in response.text


def test_openapi_schema_can_be_generated_for_client_tooling(tmp_path):
    schema_path = generate_openapi(tmp_path / "openapi.json")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    paths = schema["paths"]
    assert "/api/auth/verify" in paths
    assert "/api/health" in paths
    assert "/api/jobs/replay" in paths
    assert "/api/runs" in paths
    assert "ConsoleBearer" in schema["components"]["securitySchemes"]
