import numpy as np
import pandas as pd

from services.agents.macro_agent import MacroAgent
from services.agents.trigger_agent import TradeProposal, TriggerDecision
from services.audit.audit_service import AuditService
from services.execution.oms import MockBroker, OrderManagementSystem
from services.replay.replay_runner import ReplayConfig, ReplayRunner
from services.risk.risk_gate import RiskGate
from console.api.models import DecisionTrace


class _DeterministicForecaster:
    def forecast(self, *, bars_df, x_ts, y_ts, pred_len):
        return {
            "entry_price": float(bars_df["close"].iloc[-1]),
            "pred_len": pred_len,
            "summary": {
                "calibration_observation_count": 0,
                "path_summary": {
                    "terminal_return_mean": 0.001,
                    "terminal_return_std": 0.002,
                    "terminal_return_samples": [-0.002, 0.001, 0.003],
                },
            },
        }


def _market_data(rows: int = 32) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq="5min",
        tz="UTC",
        name="timestamps",
    )
    close = 2000.0 + np.arange(rows, dtype=float) * 0.1
    open_price = close - 0.02
    return pd.DataFrame(
        {
            "open": open_price,
            "high": close + 0.05,
            "low": open_price - 0.05,
            "close": close,
            "volume": np.full(rows, 500.0),
            "amount": np.zeros(rows),
        },
        index=timestamps,
    )


def test_replay_artifacts_serialize_approved_risk_execution_and_exit(tmp_path):
    risk_gate = RiskGate(b"test-risk-secret-that-is-at-least-32-bytes", minimum_history=2)
    broker = MockBroker(initial_equity=10_000, auto_fill=True)
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    macro = MacroAgent(
        lambda prompt, text: {
            "event_type": "Other",
            "expected_impact": 0.0,
            "confidence": 1.0,
            "blackout_active": False,
            "scheduled_at": None,
        }
    )

    def trigger(_forecast, _macro, history, **_options):
        entry = float(history["close"].iloc[-1])
        proposal = TradeProposal(
            side="long",
            entry_zone=(entry, entry),
            invalidation_level=entry - 2,
            target_level=entry + 4,
            risk_reward_ratio=2,
        )
        return TriggerDecision(
            approved=True,
            proposal=proposal,
            rejection_reasons=(),
            kronos_edge=0.01,
            round_trip_cost=0.001,
            macro_adjusted_confidence=0.8,
        )

    runner = ReplayRunner(
        forecaster=_DeterministicForecaster(),
        macro_agent=macro,
        risk_gate=risk_gate,
        oms=oms,
        audit_service=AuditService(tmp_path / "audit.jsonl"),
        config=ReplayConfig(
            lookback=8,
            pred_len=3,
            initial_equity=10_000,
            risk_pct=0.005,
            max_data_age_seconds=86_400,
        ),
        trigger_evaluator=trigger,
    )
    try:
        result = runner.run(
            _market_data(),
            symbol="XAU/USD",
            stride=3,
            seed=19,
            run_id="artifact-run",
        )
    finally:
        oms.shutdown()

    artifacts = result.artifacts
    assert len(artifacts["bars"]) == 32
    assert len(artifacts["decisions"]) > 0
    decision = artifacts["decisions"][0]
    DecisionTrace.model_validate(decision)
    assert decision["outcome"] == "executed", decision["rejection_reasons"]
    assert decision["approval"]["signature_verified"] is True
    assert decision["execution"]["state"] == "Filled"
    assert decision["exit"]["state"] == "closed"
    assert all(
        check["status"] in {"PASS", "FAIL", "NOT_EVALUATED"}
        for check in decision["risk_gate"]["checks"]
    )
    assert decision["risk_gate"]["checks"]
    assert artifacts["bars"][8]["markers"][0]["kind"] == "entry"
    assert "signature" not in decision["approval"]
    assert decision["forecaster"]["bands"][0]["conformal_lower_price"] is None
