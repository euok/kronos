from dataclasses import FrozenInstanceError, replace
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from services.agents.macro_agent import MacroAgent
from services.agents.trigger_agent import TradeProposal, TriggerDecision
from services.audit.audit_service import AuditService
from services.execution.oms import MockBroker, OrderManagementSystem, OrderState
from services.instruments import InstrumentSpec, register_replay_instrument
from services.replay.replay_runner import ReplayConfig, ReplayRunner, load_market_data
from services.risk.risk_gate import RiskGate, RiskLimits


SECRET = b"end-to-end-test-secret-with-at-least-32-bytes"
REPLAY_INSTRUMENTS = register_replay_instrument(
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
REPLAY_INSTRUMENTS = register_replay_instrument(
    InstrumentSpec(
        symbol="AAA",
        asset_class="FX",
        tick_size=0.01,
        lot_step=0.01,
        min_lot=0.01,
        max_lot=1_000_000.0,
        max_notional_usd=1_000_000_000.0,
    ),
    REPLAY_INSTRUMENTS,
)
REPLAY_INSTRUMENTS = register_replay_instrument(
    InstrumentSpec(
        symbol="BBB",
        asset_class="FX",
        tick_size=0.01,
        lot_step=0.01,
        min_lot=0.01,
        max_lot=1_000_000.0,
        max_notional_usd=1_000_000_000.0,
    ),
    REPLAY_INSTRUMENTS,
)


class MockForecaster:
    model_identifier = "test-model-id"
    tokenizer_identifier = "test-tokenizer-id"

    def forecast(self, *, bars_df, x_ts, y_ts, pred_len):
        assert len(bars_df) == len(x_ts)
        assert len(y_ts) == pred_len
        entry = float(bars_df["close"].iloc[-1])
        return {
            "entry_price": entry,
            "model_fingerprint": "test-model-fingerprint",
            "paths": [
                pd.DataFrame(
                    {
                        "close": [entry + 0.1, entry + 0.2],
                    }
                )
            ],
            "summary": {
                "confidence_score": 0.9,
                "calibration_observation_count": 8,
                "horizons": [
                    {
                        "cumulative_return_quantiles": {
                            "q10": -0.01,
                            "q50": 0.0,
                            "q90": 0.01,
                        },
                        "calibrated_cumulative_return_interval": {
                            "lower": -0.02,
                            "upper": 0.02,
                        },
                    }
                ],
                "path_summary": {
                    "terminal_close_mean": entry + 1.0,
                    "terminal_return_std": 0.001,
                    "terminal_return_samples": [-0.01, 0.0, 0.01],
                },
            },
        }


def trigger_evaluator(forecast, macro, bars, **kwargs):
    entry = float(forecast["entry_price"])
    return TriggerDecision(
        approved=True,
        proposal=TradeProposal(
            side="long",
            entry_zone=(entry, entry),
            invalidation_level=entry - 2,
            target_level=entry + 2,
            risk_reward_ratio=1.0,
        ),
        rejection_reasons=(),
        kronos_edge=1.0,
        round_trip_cost=0.0,
        macro_adjusted_confidence=0.9 * macro.confidence,
    )


def market_data(rows=12):
    timestamps = pd.date_range("2020-01-02", periods=rows, freq="D", tz="UTC")
    close = 100 + np.arange(rows, dtype=float) * 0.1
    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": close,
            "high": close + 0.4,
            "low": close - 0.4,
            "close": close,
            "volume": np.full(rows, 1000.0),
        }
    )


def make_runner(audit_path: Path):
    risk_gate = RiskGate(
        SECRET,
        instrument_specs=REPLAY_INSTRUMENTS,
        minimum_history=2,
        limits=RiskLimits(
            min_risk_pct=0.001,
            max_risk_pct=0.01,
            max_open_positions=5,
        ),
    )
    broker = MockBroker(
        fill_price_provider=lambda approval: approval.entry_price + 0.1,
    )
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
    audit = AuditService(audit_path)
    runner = ReplayRunner(
        forecaster=MockForecaster(),
        macro_agent=macro,
        risk_gate=risk_gate,
        oms=oms,
        audit_service=audit,
        config=ReplayConfig(
            lookback=3,
            pred_len=2,
            initial_equity=100_000,
            risk_pct=0.0025,
            contract_value=1.0,
            max_slippage=0.5,
            minimum_risk_reward=1.0,
            periods_per_year=252,
        ),
        macro_events_provider=lambda now, bars: [
            {"text": "No scheduled high-impact event", "timestamp": now}
        ],
        trigger_evaluator=trigger_evaluator,
    )
    return runner, oms, broker, audit


def test_end_to_end_replay_audits_each_component_and_reports_performance(tmp_path):
    runner, oms, broker, audit = make_runner(tmp_path / "replay.jsonl")
    try:
        report = runner.run(market_data(), symbol="TEST", seed=314)

        assert report["bars_processed"] == 8
        assert report["trades"] == report["approved_orders"] == 8
        assert report["win_rate"] == 1.0
        assert report["profit_factor"] is None
        assert report["sharpe_ratio"] >= 0
        assert report["maximum_drawdown"] == 0
        assert report["average_slippage"] == pytest.approx(0.1)
        assert report["final_equity"] > report["initial_equity"]

        run_events = [
            event for event in audit.events if event.run_id == report["run_id"]
        ]
        components = {event.component for event in run_events}
        assert {"A1", "A2", "A3", "A4", "A5", "A6"} <= components
        replay_started = next(
            event for event in run_events
            if event.component == "A6" and event.event_type == "replay_started"
        )
        assert replay_started.payload["seed"] == 314
        assert replay_started.payload["model_identifier"] == "test-model-id"
        assert replay_started.payload["tokenizer_identifier"] == "test-tokenizer-id"
        forecast_event = next(
            event for event in run_events
            if event.component == "A1" and event.event_type == "forecast"
        )
        assert "paths" not in forecast_event.payload
        assert "terminal_return_samples" not in forecast_event.payload["summary"]["uncertainty"]
        assert forecast_event.payload["summary"]["bands"][0]["q10_price"] < (
            forecast_event.payload["entry_price"]
        )
        assert forecast_event.payload["summary"]["uncertainty"]["terminal_return_std"] == 0.001
        exit_events = [
            event
            for event in run_events
            if event.component == "A6"
            and event.event_type == "exit_order_generated"
        ]
        allowed_exit_reasons = {
            "STOP_LOSS",
            "PARTIAL_1R",
            "TRAILING_STOP",
            "TIME_DECAY",
            "TAKE_PROFIT",
        }
        assert exit_events
        assert {
            event.payload["reason"] for event in exit_events
        } <= allowed_exit_reasons
        assert any(
            event.event_type == "trade_outcome"
            and event.payload["exit_reason"] in allowed_exit_reasons
            for event in run_events
        )
        assert any(
            event.event_type == "risk_approval"
            and event.payload["approval"]["signature"]
            for event in run_events
        )
        assert any(
            event.event_type == "order_state"
            and event.payload["state"] == OrderState.FILLED.value
            and event.payload["average_fill_price"] is not None
            for event in run_events
        )
        assert any(event.event_type == "fill" for event in run_events)
        assert any(event.event_type == "execution_slippage" for event in run_events)
        assert all(
            event.latency_ms is not None
            for event in run_events
            if event.event_type
            in {
                "forecast",
                "macro_assessment",
                "trigger_decision",
                "risk_approval",
                "order_state",
            }
        )
        assert audit.verify_chain()
        assert broker.list_positions() == ()
        assert oms.positions == ()
    finally:
        oms.shutdown()


def test_replay_records_forecast_outcomes_only_after_horizon_expiry(tmp_path):
    class OutcomeRecorder(MockForecaster):
        def __init__(self):
            self.events = []

        def forecast(self, **kwargs):
            result = super().forecast(**kwargs)
            self.events.append(("forecast", float(kwargs["bars_df"]["close"].iloc[-1])))
            return result

        def record_outcome(self, forecast, actual_close):
            self.events.append(("outcome", np.asarray(actual_close).copy()))

    runner, oms, broker, audit = make_runner(tmp_path / "maturity.jsonl")
    recorder = OutcomeRecorder()
    runner.forecaster = recorder
    data = market_data()
    try:
        runner.run(data, symbol="TEST", seed=29)
        assert [event[0] for event in recorder.events[:3]] == [
            "forecast",
            "forecast",
            "outcome",
        ]
        np.testing.assert_array_equal(
            recorder.events[2][1],
            data["close"].to_numpy(dtype=float)[3:5],
        )
        assert sum(event[0] == "outcome" for event in recorder.events) == sum(
            event[0] == "forecast" for event in recorder.events
        )
    finally:
        oms.shutdown()


def test_replay_does_not_calibrate_forecasts_when_halted_before_expiry(tmp_path):
    class OutcomeRecorder(MockForecaster):
        def __init__(self):
            self.forecasts = 0
            self.outcomes = 0

        def forecast(self, **kwargs):
            self.forecasts += 1
            return super().forecast(**kwargs)

        def record_outcome(self, forecast, actual_close):
            self.outcomes += 1

    calls = 0

    def halt_at_second_decision():
        nonlocal calls
        calls += 1
        return calls >= 2

    runner, oms, _, _ = make_runner(tmp_path / "immature.jsonl")
    recorder = OutcomeRecorder()
    runner.forecaster = recorder
    runner.stop_requested = halt_at_second_decision
    try:
        runner.run(market_data(), symbol="TEST", seed=30)
        assert recorder.forecasts == 1
        assert recorder.outcomes == 0
    finally:
        oms.shutdown()


def test_replay_realizes_pnl_only_on_the_actual_exit_bar(tmp_path, monkeypatch):
    runner, oms, _, _ = make_runner(tmp_path / "sequential-exits.jsonl")
    observed_contexts = []
    evaluate = runner.risk_gate.evaluate

    def capture_context(proposal, context, **kwargs):
        observed_contexts.append(context)
        return evaluate(proposal, context, **kwargs)

    monkeypatch.setattr(runner.risk_gate, "evaluate", capture_context)
    try:
        report = runner.run(market_data(8), symbol="TEST", seed=91)
    finally:
        oms.shutdown()

    by_timestamp = {
        pd.Timestamp(context.now): context for context in observed_contexts
    }
    timestamps = pd.date_range(
        "2020-01-02", periods=8, freq="D", tz="UTC"
    )
    entry_bar = timestamps[3]
    next_bar = timestamps[4]
    exit_bar = timestamps[5]

    assert by_timestamp[next_bar].open_positions == 1
    assert by_timestamp[next_bar].open_position_risk > 0
    assert by_timestamp[next_bar].equity == pytest.approx(100_000)
    assert by_timestamp[next_bar].daily_pnl == pytest.approx(0)
    assert by_timestamp[exit_bar].equity > 100_000
    first_trade = next(
        trade for trade in report["trade_results"]
        if trade["decision_id"].endswith(":3")
    )
    assert pd.Timestamp(first_trade["exit_timestamp"]) == next_bar
    assert pd.Timestamp(first_trade["exit_timestamp"]) > entry_bar


def test_overlapping_replay_signals_see_active_position_risk(
    tmp_path,
    monkeypatch,
):
    runner, oms, _, _ = make_runner(tmp_path / "overlapping-risk.jsonl")
    runner.config = replace(
        runner.config,
        pred_len=4,
        max_hold_bars=4,
    )
    observed_contexts = []
    evaluate = runner.risk_gate.evaluate

    def capture_context(proposal, context, **kwargs):
        observed_contexts.append(context)
        return evaluate(proposal, context, **kwargs)

    monkeypatch.setattr(runner.risk_gate, "evaluate", capture_context)
    try:
        runner.run(market_data(10), symbol="TEST", seed=92)
    finally:
        oms.shutdown()

    contexts_by_bar = {
        pd.Timestamp(context.now): context for context in observed_contexts
    }
    data_index = pd.date_range(
        "2020-01-02", periods=10, freq="D", tz="UTC"
    )
    assert contexts_by_bar[data_index[4]].open_positions == 1
    assert contexts_by_bar[data_index[5]].open_positions == 2
    assert contexts_by_bar[data_index[6]].open_positions == 3
    assert (
        contexts_by_bar[data_index[6]].open_position_risk
        > contexts_by_bar[data_index[5]].open_position_risk
        > contexts_by_bar[data_index[4]].open_position_risk
        > 0
    )


def test_replay_stride_evaluates_only_matching_windows(tmp_path):
    runner, oms, broker, audit = make_runner(tmp_path / "strided-replay.jsonl")
    try:
        report = runner.run(market_data(), symbol="TEST", stride=3)

        assert report["bars_processed"] == 3
        assert len(
            [
                event
                for event in audit.events
                if event.run_id == report["run_id"]
                and event.event_type == "trigger_decision"
            ]
        ) == 3
        assert broker.list_positions() == ()
    finally:
        oms.shutdown()


def test_trigger_rejection_records_risk_gate_as_not_evaluated(tmp_path):
    runner, oms, broker, audit = make_runner(tmp_path / "rejected-replay.jsonl")
    runner.trigger_evaluator = lambda *args, **kwargs: TriggerDecision(
        approved=False,
        proposal=None,
        rejection_reasons=("test_a3_rejection",),
        kronos_edge=0.0,
        round_trip_cost=0.0,
        macro_adjusted_confidence=0.0,
    )
    try:
        report = runner.run(market_data(), symbol="TEST")
        a4_events = [
            event
            for event in audit.events
            if event.run_id == report["run_id"] and event.component == "A4"
        ]

        assert [event.event_type for event in a4_events] == ["risk_not_evaluated"] * 8
        assert all(
            event.payload["a3_rejection_reasons"] == ["test_a3_rejection"]
            for event in a4_events
        )
        assert broker.list_positions() == ()
    finally:
        oms.shutdown()


def test_audit_records_are_immutable_hash_chained_and_reloadable(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = AuditService(path)
    first = audit.record(
        "A1",
        "forecast",
        {"prices": [1, 2]},
        run_id="run",
        timestamp=datetime(2020, 1, 1),
    )
    copied_payload = first.payload
    copied_payload["prices"].append(3)

    assert first.payload == {"prices": [1, 2]}
    with pytest.raises(FrozenInstanceError):
        first.event_type = "changed"
    assert audit.verify_chain()

    reloaded = AuditService(path)
    assert len(reloaded.events) == 1
    assert reloaded.events[0].event_hash == first.event_hash
    reloaded.record("A2", "macro_assessment", {}, run_id="run")
    assert reloaded.verify_chain()


def test_audit_chain_verification_hashes_only_new_events(tmp_path, monkeypatch):
    audit = AuditService(tmp_path / "incremental-audit.jsonl")
    hash_calls = 0
    original_hash = AuditService._hash

    def count_hash(unsigned_fields):
        nonlocal hash_calls
        hash_calls += 1
        return original_hash(unsigned_fields)

    monkeypatch.setattr(AuditService, "_hash", staticmethod(count_hash))
    audit.record("A1", "first", {}, run_id="run")
    assert audit.verify_chain()

    audit.record("A1", "second", {}, run_id="run")
    calls_before_verify = hash_calls
    assert audit.verify_chain()
    assert hash_calls == calls_before_verify + 1

    calls_before_repeat = hash_calls
    assert audit.verify_chain()
    assert hash_calls == calls_before_repeat


def test_audit_rejects_tampered_persistent_log(tmp_path):
    path = tmp_path / "tampered.jsonl"
    audit = AuditService(path)
    audit.record("A1", "forecast", {"close": 100.0}, run_id="run")
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["payload_json"] = '{"close":101.0}'
    path.write_text(json.dumps(stored), encoding="utf-8")

    assert audit.verify_chain() is False
    with pytest.raises(ValueError, match="hash-chain verification failed"):
        AuditService(path)


def test_replay_loader_validates_and_sorts_timestamped_csv(tmp_path):
    path = tmp_path / "market.csv"
    source = market_data().iloc[::-1]
    source.to_csv(path, index=False)

    loaded = load_market_data(path)

    assert loaded.index.is_monotonic_increasing
    assert loaded.index.is_unique
    assert "amount" in loaded.columns
    assert loaded.shape[0] == len(source)


def test_directory_replay_combines_instrument_reports(tmp_path):
    market_data().to_csv(tmp_path / "AAA.csv", index=False)
    market_data().to_csv(tmp_path / "BBB.csv", index=False)
    runner, oms, broker, audit = make_runner(tmp_path / "directory-replay.jsonl")
    try:
        report = runner.run(tmp_path)

        assert report["symbol"] == "AAA,BBB"
        assert report["trades"] == 16
        assert report["approved_orders"] == 16
        assert report["final_equity"] == pytest.approx(
            report["initial_equity"] + report["net_pnl"]
        )
        assert report["periods_per_year"] == 252
        assert broker.list_positions() == ()
    finally:
        oms.shutdown()


def test_replay_rejects_live_broker(tmp_path):
    risk_gate = RiskGate(SECRET, minimum_history=2)
    oms = OrderManagementSystem(
        risk_gate,
        MockBroker(),
        auto_reconcile=False,
    )
    class LiveBroker:
        pass

    oms.broker = LiveBroker()
    try:
        with pytest.raises(TypeError, match="MockBroker"):
            ReplayRunner(
                forecaster=MockForecaster(),
                macro_agent=MacroAgent(lambda prompt, text: {}),
                risk_gate=risk_gate,
                oms=oms,
                audit_service=AuditService(),
            )
    finally:
        oms.shutdown()
