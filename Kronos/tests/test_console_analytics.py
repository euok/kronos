from datetime import datetime, timedelta, timezone
import uuid

import pytest
from fastapi.testclient import TestClient

from console.api.app import AUTH_TOKEN_ENV, RISK_SECRET_ENV, create_app
from services.audit.audit_service import AuditService


TOKEN = "analytics-console-token-with-at-least-thirty-two-bytes"
RISK_KEY = "analytics-risk-hmac-key-with-at-least-thirty-two-bytes"


def _tca(
    *,
    fees: float,
    execution: float,
    delay: float,
    opportunity: float,
    notional: float,
) -> dict[str, float]:
    total = fees + execution + delay + opportunity
    return {
        "benchmark_notional_usd": notional,
        "explicit_fees_usd": fees,
        "execution_cost_usd": execution,
        "delay_cost_usd": delay,
        "opportunity_cost_usd": opportunity,
        "total_is_usd": total,
        "execution_slippage_bps": execution / 1000 * 10_000,
    }


def _fixture_run(application, *, seed: int, pnl_offset: float = 0.0, variant: str = "base") -> str:
    run_id = uuid.uuid4().hex
    now = datetime(2026, 2, 5, tzinfo=timezone.utc)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bars = [
        {
            "index": index,
            "timestamp": (start + timedelta(days=index)).isoformat(),
            "open": 100 + index * 0.1,
            "high": 100.2 + index * 0.1,
            "low": 99.9 + index * 0.1,
            "close": 100 + index * 0.1,
            "volume": 1000,
            "regime_label": "CALM" if index % 2 == 0 else "ELEVATED",
            "permutation_entropy": 0.4 + (index % 3) * 0.1,
            "efficiency_ratio": 0.6,
            "blackout_active": False,
            "stop_loss": None,
            "take_profit": None,
            "markers": [],
        }
        for index in range(35)
    ]
    forecast_band = {
        "horizon": 1,
        "timestamp": bars[4]["timestamp"],
        "q10_price": 100.2,
        "q50_price": 100.5,
        "q90_price": 100.7,
        "conformal_lower_price": 100.2,
        "conformal_upper_price": 100.6,
    }
    decisions = [
        {
            "decision_id": f"{run_id}:d1",
            "symbol": "XAU/USD",
            "timestamp": bars[4]["timestamp"],
            "bar_index": 4,
            "outcome": "executed",
            "rejection_stage": None,
            "rejection_reasons": [],
            "forecaster": {
                "bands": [forecast_band],
                "calibration_observation_count": 12,
                "uncertainty": {"terminal_return_std": 0.01},
            },
            "macro": {
                "regime_label": "CALM",
                "permutation_entropy": 0.5,
                "blackout_active": False,
            },
            "trigger": {
                "setup_identified": True,
                "net_alpha": 0.004,
                "normalized_entropy": 0.4,
                "efficiency_ratio": 0.6,
            },
            "risk_gate": {
                "evaluated": True,
                "approved": True,
                "rejection_reasons": [],
                "checks": [
                    {"name": "portfolio_var", "status": "PASS", "measured": 80, "limit": 100}
                ],
            },
            "execution": {
                "state": "Filled",
                "fill": {"units": 1, "average_fill_price": 100.4},
            },
        },
        {
            "decision_id": f"{run_id}:d2",
            "symbol": "EUR/USD",
            "timestamp": bars[15]["timestamp"],
            "bar_index": 15,
            "outcome": "rejected",
            "rejection_stage": "risk_gate",
            "rejection_reasons": ["maximum_drawdown_exceeded"],
            "forecaster": {
                "bands": [{
                    **forecast_band,
                    "timestamp": bars[15]["timestamp"],
                    "q10_price": 101.4,
                    "q50_price": 101.5,
                    "q90_price": 101.6,
                    "conformal_lower_price": 101.4,
                    "conformal_upper_price": 101.6,
                }],
                "calibration_observation_count": 12,
                "uncertainty": {"terminal_return_std": 0.02},
            },
            "macro": {
                "regime_label": "STRESSED",
                "permutation_entropy": 0.8,
                "blackout_active": True,
            },
            "trigger": {
                "setup_identified": True,
                "net_alpha": 0.002,
                "normalized_entropy": 0.8,
                "efficiency_ratio": 0.3,
            },
            "risk_gate": {
                "evaluated": True,
                "approved": False,
                "rejection_reasons": ["maximum_drawdown_exceeded"],
                "checks": [
                    {"name": "maximum_drawdown", "status": "FAIL", "measured": 0.2, "limit": 0.15}
                ],
            },
            "execution": {"state": "not_submitted", "fill": None},
        },
    ]
    trade_results = [
        {
            "decision_id": f"{run_id}:d1",
            "symbol": "XAU/USD",
            "side": "long",
            "units": 1.0,
            "pnl": 20.0 + pnl_offset,
            "return": (20.0 + pnl_offset) / 1000,
            "equity_before": 1000.0,
            "equity_after": 1020.0 + pnl_offset,
            "exit_timestamp": bars[10]["timestamp"],
            "exit_reason": "target",
            "tca": _tca(fees=1, execution=2, delay=0.5, opportunity=0.2, notional=1000),
        },
        {
            "decision_id": f"{run_id}:d3",
            "symbol": "EUR/USD",
            "side": "short",
            "units": 2.0,
            "pnl": -10.0,
            "return": -10 / 1020,
            "equity_before": 1020.0 + pnl_offset,
            "equity_after": 1010.0 + pnl_offset,
            "exit_timestamp": bars[20]["timestamp"],
            "exit_reason": "stop",
            "tca": _tca(fees=2, execution=3, delay=0, opportunity=1, notional=1000),
        },
    ]
    config = {
        "data_file": "synthetic.csv",
        "symbol": "XAU/USD",
        "bars": 35,
        "step": 1,
        "lookback": 4,
        "pred_len": 1,
        "seed": seed,
        "variant": variant,
    }
    run_store = application.state.run_store
    run_store.create(
        run_id,
        {
            "run_id": run_id,
            "status": "queued",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "config_digest": f"digest-{seed}",
            "model_revision": "stub-v1",
            "tokenizer_revision": "stub-tokenizer-v1",
            "code_git_commit": "test-commit",
            "seed": seed,
            "config": config,
        },
    )
    run_store.update(
        run_id,
        status="completed",
        result={
            "initial_equity": 1000,
            "final_equity": 1010 + pnl_offset,
            "periods_per_year": 252,
            "net_pnl": 10 + pnl_offset,
            "trade_results": trade_results,
        },
        artifacts={"bars": bars, "decisions": decisions},
    )
    audit = AuditService(application.state.run_store.root / run_id / "audit.jsonl")
    for component, latency in (
        ("A1", 1.0),
        ("A1", 3.0),
        ("A2", 2.0),
        ("A3", 4.0),
        ("A4", 5.0),
        ("A5", 6.0),
        ("A6", None),
    ):
        audit.record(
            component,
            "forecast" if component == "A1" else "stage_event",
            {},
            run_id=run_id,
            latency_ms=latency,
        )
    return run_id


@pytest.fixture
def analytics_console(tmp_path, monkeypatch):
    monkeypatch.setenv(AUTH_TOKEN_ENV, TOKEN)
    monkeypatch.setenv(RISK_SECRET_ENV, RISK_KEY)
    application = create_app(
        token=TOKEN,
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    with TestClient(application) as client:
        run_a = _fixture_run(application, seed=3)
        run_b = _fixture_run(application, seed=9, pnl_offset=5)
        run_different = _fixture_run(
            application,
            seed=12,
            variant="different",
        )
        yield client, application, (run_a, run_b, run_different)


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def test_analytics_endpoint_requires_auth_and_returns_metrics_and_filtered_trades(
    analytics_console,
):
    client, _, run_ids = analytics_console
    run_id = run_ids[0]
    assert client.get(f"/api/runs/{run_id}/analytics").status_code == 401

    response = client.get(
        f"/api/runs/{run_id}/analytics?side=long&winning=true&offset=0&limit=1",
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["metrics"]["trade_count"] == 2
    assert payload["metrics"]["total_return"] == pytest.approx(0.01)
    assert payload["metrics"]["total_pnl"] == pytest.approx(10)
    assert payload["metrics"]["win_rate"] == pytest.approx(0.5)
    assert payload["metrics"]["turnover"] == pytest.approx(2000 / 1005)
    assert payload["equity_curve"][-1]["value"] == pytest.approx(1010)
    assert payload["drawdown_curve"][-1]["value"] < 0
    assert sum(item["count"] for item in payload["return_histogram"]) == 2
    assert payload["monthly_returns"][0]["month"] == 1
    assert payload["costs"]["commission_usd"] == pytest.approx(3)
    assert payload["costs"]["slippage_usd"] == pytest.approx(5)
    assert payload["costs"]["spread_usd"] is None
    assert payload["matching_trades"] == 1
    assert len(payload["trades"]) == 1
    assert payload["trades"][0]["side"] == "long"


def test_agent_metrics_use_audit_latencies_and_label_missing_instrumentation(
    analytics_console,
):
    client, _, run_ids = analytics_console
    assert client.get(f"/api/runs/{run_ids[0]}/agents").status_code == 401
    response = client.get(
        f"/api/runs/{run_ids[0]}/agents",
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["audit_chain_status"] == "intact"
    assert [agent["agent"] for agent in payload["agents"]] == [
        "Forecaster",
        "Macro/Regime",
        "Trigger",
        "Risk Gate",
        "OMS/Execution",
        "Audit",
    ]
    forecaster = payload["agents"][0]
    assert forecaster["call_count"] is None
    assert forecaster["error_count"] is None
    assert forecaster["timeout_count"] is None
    assert forecaster["latency"]["sample_count"] == 2
    assert forecaster["latency"]["p50_ms"] == pytest.approx(2)
    assert forecaster["metrics"]["directional_hit_rate"] == 1
    assert forecaster["metrics"]["conformal_coverage"] == 1
    macro = payload["agents"][1]["metrics"]
    assert macro["time_in_regime"]["CALM"] > 0
    assert macro["blackout_count"] == 1
    assert macro["counterfactual_blocked_trade_win_rate"] is None
    trigger = payload["agents"][2]["metrics"]
    assert trigger["signals_generated"] == 2
    assert trigger["signals_taken"] == 1
    assert payload["agents"][3]["metrics"]["rejections_by_reason"] == {
        "maximum_drawdown_exceeded": 1
    }
    assert payload["agents"][4]["metrics"]["reconciliation_mismatches"] is None
    assert "error counts" in forecaster["not_instrumented"]


def test_compare_and_seed_sweep_validate_run_count_and_configuration(analytics_console):
    client, _, run_ids = analytics_console
    headers = _headers()
    compare_params = [("run_ids", run_ids[0]), ("run_ids", run_ids[1])]
    assert client.get("/api/runs/compare", params=compare_params).status_code == 401
    assert client.get("/api/runs/seeds", params=compare_params).status_code == 401
    compare = client.get(
        "/api/runs/compare",
        params=compare_params,
        headers=headers,
    )
    assert compare.status_code == 200
    assert len(compare.json()["runs"]) == 2
    assert "seed" in compare.json()["configuration_differences"]
    assert client.get(
        "/api/runs/compare",
        params=[("run_ids", run_ids[0])],
        headers=headers,
    ).status_code == 422

    sweep = client.get(
        "/api/runs/seeds",
        params=[("run_ids", run_ids[0]), ("run_ids", run_ids[1])],
        headers=headers,
    )
    assert sweep.status_code == 200
    assert len(sweep.json()["runs"]) == 2
    total_return = sweep.json()["metric_distributions"]["total_return"]
    assert total_return["count"] == 2
    assert total_return["standard_deviation"] > 0

    mismatch = client.get(
        "/api/runs/seeds",
        params=[("run_ids", run_ids[0]), ("run_ids", run_ids[2])],
        headers=headers,
    )
    assert mismatch.status_code == 422


def test_agent_endpoint_reports_audit_chain_tampering_and_incomplete_runs(analytics_console):
    client, application, run_ids = analytics_console
    audit_path = application.state.run_store.root / run_ids[0] / "audit.jsonl"
    contents = audit_path.read_text(encoding="utf-8")
    audit_path.write_text(contents.replace('"latency_ms":1.0', '"latency_ms":99.0'), encoding="utf-8")
    response = client.get(
        f"/api/runs/{run_ids[0]}/agents",
        headers=_headers(),
    )
    assert response.status_code == 200
    assert response.json()["audit_chain_status"] == "broken"
    assert response.json()["audit_first_broken_line"] == 1

    active_id = uuid.uuid4().hex
    application.state.run_store.create(
        active_id,
        {
            "run_id": active_id,
            "status": "running",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    assert client.get(
        f"/api/runs/{active_id}/analytics",
        headers=_headers(),
    ).status_code == 409
