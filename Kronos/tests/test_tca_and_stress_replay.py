import json
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from services.agents.macro_agent import (
    MacroAgent,
    calculate_permutation_entropy,
)
from services.agents.trigger_agent import TradeProposal, TriggerDecision
from services.audit.audit_service import AuditService
from services.execution.oms import (
    BrokerOrder,
    MockBroker,
    OrderManagementSystem,
    OrderState,
)
from services.instruments import InstrumentSpec, register_replay_instrument
from services.replay.replay_runner import ReplayConfig, ReplayRunner
from services.risk.risk_gate import RiskGate, RiskLimits
from services.tca import SlippageCalibrator, TCATracker, TradeTCARecord


SECRET = b"tca-test-risk-secret-with-at-least-32-bytes"
STRESS_SPEC = InstrumentSpec(
    symbol="STRESS",
    asset_class="FX",
    tick_size=0.01,
    lot_step=0.01,
    min_lot=0.01,
    max_lot=1_000_000.0,
    max_notional_usd=1_000_000_000.0,
)
STRESS_INSTRUMENTS = register_replay_instrument(STRESS_SPEC)


def _record(side: str, **overrides) -> TradeTCARecord:
    values = {
        "symbol": "TEST",
        "decision_id": "decision",
        "side": side,
        "decision_price": 100.0,
        "arrival_price": 101.0 if side.upper() in {"BUY", "LONG"} else 99.0,
        "target_qty": 10.0,
        "filled_qty": 6.0,
        "avg_fill_price": 102.0 if side.upper() in {"BUY", "LONG"} else 98.0,
        "explicit_fees": 3.0,
        "end_of_window_price": 104.0 if side.upper() in {"BUY", "LONG"} else 96.0,
        "contract_multiplier": 2.0,
        "post_fill_closes": (103.0, 102.5, 101.0, 100.0, 99.0, 98.0),
    }
    return TradeTCARecord(**{**values, **overrides})


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_tca_exactly_decomposes_implementation_shortfall_for_partial_fills(side):
    record = _record(side)

    assert record.delay_cost_usd == pytest.approx(12.0)
    assert record.execution_cost_usd == pytest.approx(12.0)
    assert record.explicit_fees_usd == pytest.approx(3.0)
    assert record.opportunity_cost_usd == pytest.approx(32.0)
    assert record.total_is_usd == pytest.approx(
        record.delay_cost_usd
        + record.execution_cost_usd
        + record.explicit_fees_usd
        + record.opportunity_cost_usd
    )
    assert record.total_is_usd == pytest.approx(59.0)
    assert record.total_is_bps == pytest.approx(295.0)
    assert record.total_is_bps == pytest.approx(
        sum(
            (
                record.delay_cost_bps,
                record.execution_cost_bps,
                record.explicit_fees_bps,
                record.opportunity_cost_bps,
            )
        )
    )


def test_post_fill_markouts_use_directional_moves_at_requested_bar_horizons():
    buy = _record("BUY")
    sell = _record("SELL")

    assert buy.markout_1bar_bps == pytest.approx((103 - 102) / 102 * 10_000)
    assert buy.markout_3bar_bps == pytest.approx((101 - 102) / 102 * 10_000)
    assert buy.markout_6bar_bps == pytest.approx((98 - 102) / 102 * 10_000)
    assert sell.markout_1bar_bps == pytest.approx((98 - 103) / 98 * 10_000)
    assert sell.markout_3bar_bps == pytest.approx((98 - 101) / 98 * 10_000)
    assert sell.markout_6bar_bps == pytest.approx((98 - 98) / 98 * 10_000)

    partial_window = _record("BUY", post_fill_closes=(103.0, 102.0))
    assert partial_window.markout_1bar_bps is not None
    assert partial_window.markout_3bar_bps is None
    assert partial_window.markout_6bar_bps is None


def test_slippage_calibrator_gates_clamps_rolls_back_and_is_policy_isolated():
    realized = [_record("BUY", arrival_price=100.0, avg_fill_price=100.1) for _ in range(3)]
    calibrator = SlippageCalibrator(
        initial_expected_bps=1.0,
        min_samples=3,
        max_step_bps=2.0,
    )
    assert calibrator.update(realized[:2]) == 1.0
    assert calibrator.snapshots == ()
    assert calibrator.update(realized) == pytest.approx(3.0)
    assert calibrator.snapshots[-1].sample_count == 3
    assert calibrator.rollback() == 1.0
    with pytest.raises(RuntimeError, match="No slippage calibration snapshot"):
        calibrator.rollback()

    risk_gate = RiskGate(SECRET, instrument_specs=STRESS_INSTRUMENTS, minimum_history=2)
    original_limits = risk_gate.limits
    assert not hasattr(calibrator, "risk_gate")
    assert not hasattr(calibrator, "kill_switch_thresholds")
    with pytest.raises((AttributeError, FrozenInstanceError)):
        risk_gate.limits = RiskLimits()
    assert risk_gate.limits is original_limits


def _stress_frame(rows: int = 125) -> pd.DataFrame:
    rng = np.random.default_rng(814)
    returns = np.zeros(rows, dtype=float)
    returns[:35] = 0.0007
    returns[35:75] = rng.normal(0.0, 0.0015, 40)
    returns[75:90] = rng.normal(0.0, 0.018, 15)
    returns[90:] = 0.0003
    close = 100.0 * np.exp(np.cumsum(returns))
    open_price = np.r_[close[0], close[:-1]]
    spread = np.maximum(0.025, np.abs(close - open_price) * 0.25)
    timestamps = list(
        pd.date_range("2026-10-01", periods=rows, freq="min", tz="UTC")
    )
    for index in range(58, rows):
        timestamps[index] += pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": open_price,
            "high": np.maximum(open_price, close) + spread,
            "low": np.minimum(open_price, close) - spread,
            "close": close,
            "volume": np.full(rows, 1_000.0),
        }
    )


class _StochasticForecaster:
    model_identifier = "stress-model"
    tokenizer_identifier = "stress-tokenizer"

    def forecast(self, *, bars_df, x_ts, y_ts, pred_len):
        del x_ts, y_ts, pred_len
        return {
            "entry_price": float(bars_df["close"].iloc[-1]),
            "stochastic_probe": float(np.random.random()),
            "summary": {
                "confidence_score": 0.9,
                "path_summary": {
                    "terminal_close_mean": float(bars_df["close"].iloc[-1]) + 1.0,
                    "terminal_return_std": 0.001,
                },
            },
        }


class _FaultInjectingBroker(MockBroker):
    def __init__(self) -> None:
        super().__init__(fill_price_provider=lambda approval: approval.entry_price + 0.02)
        self.reconciliation_reads = 0
        self.injected_order = False

    def list_orders(self):
        orders = super().list_orders()
        self.reconciliation_reads += 1
        if self.reconciliation_reads >= 22 and not self.injected_order:
            self.injected_order = True
            return orders + (
                BrokerOrder(
                    order_id="unrecognized-external-order",
                    decision_id="external-decision-id",
                    symbol="STRESS",
                    side="long",
                    units=1.0,
                    filled_units=0.0,
                    entry_price=100.0,
                    stop_loss=99.0,
                    take_profit=102.0,
                    max_slippage=1.0,
                    state=OrderState.NEW,
                    server_side_protection=True,
                ),
            )
        return orders


def _stress_trigger(forecast, macro, bars, **kwargs):
    del forecast, macro, kwargs
    entry = float(bars["close"].iloc[-1])
    return TriggerDecision(
        approved=True,
        proposal=TradeProposal(
            side="long",
            entry_zone=(entry, entry),
            invalidation_level=entry - 1.0,
            target_level=entry + 2.0,
            risk_reward_ratio=2.0,
        ),
        rejection_reasons=(),
        kronos_edge=1.0,
        round_trip_cost=0.0,
        macro_adjusted_confidence=0.9,
    )


def _stress_runner(audit_path):
    risk_gate = RiskGate(
        SECRET,
        instrument_specs=STRESS_INSTRUMENTS,
        minimum_history=2,
        limits=RiskLimits(
            min_risk_pct=0.001,
            max_risk_pct=0.01,
            max_open_positions=5,
            max_var_pct_equity=0.5,
            max_es_pct_equity=0.75,
        ),
    )
    broker = _FaultInjectingBroker()
    oms = OrderManagementSystem(risk_gate, broker, auto_reconcile=False)
    audit = AuditService(audit_path)
    runner = ReplayRunner(
        forecaster=_StochasticForecaster(),
        macro_agent=MacroAgent(lambda prompt, text: {}),
        risk_gate=risk_gate,
        oms=oms,
        audit_service=audit,
        config=ReplayConfig(
            lookback=20,
            pred_len=6,
            max_hold_bars=4,
            initial_equity=100_000.0,
            risk_pct=0.0025,
            max_data_age_seconds=90.0,
            commission_per_unit=0.001,
            exit_slippage_per_unit=0.01,
            minimum_risk_reward=1.0,
        ),
        macro_events_provider=lambda now, bars: (),
        trigger_evaluator=_stress_trigger,
    )
    return runner, oms, broker, audit


def test_multi_regime_replay_is_deterministic_fault_closed_and_tamper_evident(tmp_path):
    frame = _stress_frame()
    log_returns = np.diff(np.log(frame["close"].to_numpy()))
    assert np.std(log_returns[75:90]) > np.std(log_returns[:35]) * 5
    assert calculate_permutation_entropy(log_returns[35:75]) > 0.9

    reports = []
    audits = []
    brokers = []
    managers = []
    for run_number in (1, 2):
        runner, oms, broker, audit = _stress_runner(
            tmp_path / f"stress-{run_number}.jsonl"
        )
        try:
            report = runner.run(frame, symbol="STRESS", seed=2026)
            assert report["tca_metrics"]["trade_count"] > 0
            assert report["tca_metrics"]["total_is_usd"] == pytest.approx(
                sum(
                    item["tca"]["total_is_usd"]
                    for item in report["trade_results"]
                )
            )
            assert any(
                event.event_type == "tca_recorded"
                for event in audit.events
            )
            assert audit.verify_chain()
            risk_vetoes = [
                event
                for event in audit.events
                if event.event_type == "risk_veto"
            ]
            reasons = {
                reason
                for event in risk_vetoes
                for reason in event.payload["rejection_reasons"]
            }
            assert "market_data_stale" in reasons
            assert "reconciliation_halted" in reasons
            assert broker.injected_order
            reports.append(report)
            audits.append(audit)
            brokers.append(broker)
            managers.append(oms)
        except Exception:
            oms.shutdown()
            raise

    try:
        assert reports[0]["tca_metrics"] == reports[1]["tca_metrics"]
        probes = []
        for report, audit in zip(reports, audits):
            run_events = [
                event for event in audit.events if event.run_id == report["run_id"]
            ]
            probes.append(
                [
                    event.payload["stochastic_probe"]
                    for event in run_events
                    if event.component == "A1"
                ]
            )
        assert probes[0] == probes[1]

        audit_path = tmp_path / "stress-1.jsonl"
        stored = [json.loads(line) for line in audit_path.read_text().splitlines()]
        stored[-1]["payload_json"] = '{"tampered":true}'
        audit_path.write_text(
            "".join(json.dumps(event) + "\n" for event in stored),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="hash-chain verification failed"):
            AuditService(audit_path)
    finally:
        for oms in managers:
            oms.shutdown()


def test_tracker_aggregates_notional_weighted_shortfall_and_markouts():
    tracker = TCATracker()
    record = tracker.record(
        symbol="TEST",
        decision_id="decision",
        side="BUY",
        decision_price=100.0,
        arrival_price=101.0,
        target_qty=10.0,
        filled_qty=6.0,
        avg_fill_price=102.0,
        explicit_fees=3.0,
        end_of_window_price=104.0,
        contract_multiplier=2.0,
        post_fill_closes=(103.0, 102.5, 101.0, 100.0, 99.0, 98.0),
    )
    metrics = tracker.aggregate_metrics()

    assert metrics["trade_count"] == 1
    assert metrics["total_is_usd"] == pytest.approx(record.total_is_usd)
    assert metrics["total_is_bps"] == pytest.approx(record.total_is_bps)
    assert metrics["markout_1bar_bps"] == pytest.approx(record.markout_1bar_bps)
