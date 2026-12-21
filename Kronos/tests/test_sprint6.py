import hashlib
import json
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import ks_2samp

from model.kronos import auto_regressive_inference
from research.baselines import run_baselines
from research.report import build_report, historical_shock_report
from research.walkforward import TrialRegistry, purged_walk_forward_splits
from services.forecaster_service import (
    ConformalCalibrator,
    ForecasterHealthMonitor,
    KronosForecaster,
    path_trade_metrics,
)
from services.risk.risk_gate import RiskContext, RiskGate
from tools.fetch_oanda_candles import (
    _candle_frame,
    fetch_oanda_candles,
    main as fetch_main,
    write_dataset,
)


def _oanda_payload(times_and_prices):
    candles = []
    for timestamp, price in times_and_prices:
        quote = {
            "o": str(price),
            "h": str(price + 0.1),
            "l": str(price - 0.1),
            "c": str(price),
        }
        candles.append({
            "time": timestamp,
            "volume": 10,
            "complete": True,
            "bid": quote,
            "ask": {key: str(float(value) + 0.02) for key, value in quote.items()},
        })
    return {"candles": candles}


def test_oanda_ba_pipeline_reports_qa_and_manifest_hash(tmp_path):
    payload = _oanda_payload([
        ("2025-01-01T00:00:00Z", 100.0),
        ("2025-01-01T00:00:00Z", 100.0),
        ("2025-01-01T00:02:00Z", 100.0),
        ("2025-01-01T00:03:00Z", 200.0),
        ("2025-01-01T00:04:00Z", 100.0),
    ])

    frame, qa = _candle_frame([payload], "M1")
    manifest = write_dataset(
        frame,
        qa,
        output_dir=tmp_path,
        granularity="M1",
        source="fixture:test",
        request_count=0,
    )

    assert qa["duplicate_count"] == 1
    assert qa["gap_count"] == 1
    assert qa["outlier_count"] >= 1
    assert frame["timestamp_utc"].dt.tz is not None
    assert str(frame["timestamp_new_york"].dt.tz) == "America/New_York"
    assert manifest["timestamp_convention"] == "bar_start"
    assert manifest["price_components"] == "BA"
    assert manifest["data_sha256"] == hashlib.sha256(
        (tmp_path / manifest["data_file"]).read_bytes()
    ).hexdigest()
    assert manifest["qa_sha256"] == hashlib.sha256(
        (tmp_path / manifest["qa_file"]).read_bytes()
    ).hexdigest()
    assert json.loads((tmp_path / manifest["qa_file"]).read_text())["gap_count"] == 1


def test_oanda_pipeline_cli_runs_from_fixture_without_credentials(tmp_path, monkeypatch):
    fixture_path = tmp_path / "response.json"
    fixture_path.write_text(
        json.dumps(_oanda_payload([
            ("2025-01-01T00:00:00Z", 100.0),
            ("2025-01-01T00:01:00Z", 100.1),
        ])),
        encoding="utf-8",
    )
    monkeypatch.delenv("OANDA_PRACTICE_TOKEN", raising=False)

    result = fetch_main([
        "--fixture",
        str(fixture_path),
        "--granularity",
        "M1",
        "--output-dir",
        str(tmp_path / "output"),
    ])

    assert result == 0
    assert (tmp_path / "output" / "XAU_USD_M1_BA.parquet").is_file()
    assert (tmp_path / "output" / "XAU_USD_M1_BA.manifest.json").is_file()


def test_oanda_ba_pipeline_rejects_invalid_quote_ohlc():
    payload = _oanda_payload([("2025-01-01T00:00:00Z", 100.0)])
    payload["candles"][0]["bid"]["h"] = "99.0"
    with pytest.raises(ValueError, match="bid candle high"):
        _candle_frame([payload], "M1")


def test_oanda_api_fetch_chunks_with_ba_quote_and_forward_cursor():
    pages = [
        _oanda_payload([
            ("2025-01-01T00:00:00Z", 100.0),
            ("2025-01-01T00:01:00Z", 100.1),
        ]),
        _oanda_payload([
            ("2025-01-01T00:02:00Z", 100.2),
            ("2025-01-01T00:03:00Z", 100.3),
        ]),
    ]
    calls = []

    class Response:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(self.value).encode("utf-8")

    def opener(request, timeout):
        parsed = urlparse(request.full_url)
        query = parse_qs(parsed.query)
        calls.append((query, timeout))
        return Response(pages[len(calls) - 1])

    payloads, request_count = fetch_oanda_candles(
        token="fixture-token",
        granularity="M1",
        start="2025-01-01T00:00:00Z",
        end="2025-01-01T00:04:00Z",
        base_url="https://practice.example",
        opener=opener,
    )

    assert request_count == 2
    assert len(payloads) == 2
    assert all(call[0]["price"] == ["BA"] for call in calls)
    assert all(call[0]["granularity"] == ["M1"] for call in calls)
    assert calls[1][0]["from"] == ["2025-01-01T00:02:00Z"]


def test_path_trade_metrics_calculates_first_passage_net_ev_and_units():
    paths = np.asarray([
        [[100.0, 105.0, 99.0, 104.0]],
        [[100.0, 101.0, 97.0, 99.0]],
        [[100.0, 102.0, 99.0, 101.0]],
    ])
    result = path_trade_metrics(
        paths,
        entry_price=100.0,
        side="long",
        stop_price=98.0,
        target_price=104.0,
        round_trip_cost=0.5,
    )

    assert result["p_T"] == pytest.approx(1 / 3)
    assert result["p_S"] == pytest.approx(1 / 3)
    assert result["p_H"] == pytest.approx(1 / 3)
    assert result["ev_net_fraction"] == pytest.approx(0.005)
    assert result["unit"] == "fraction_of_entry_price"
    assert result["SE_mc"] > 0
    assert 0 < result["p_T_wilson_lower_95"] < result["p_T"]


def test_trigger_returns_path_ev_metrics_with_explicit_fraction_units():
    from services.agents.macro_agent import MacroAssessment
    from services.agents.trigger_agent import evaluate_trade_setup

    entry = 106.0
    paths = [
        pd.DataFrame({
            "open": [entry],
            "high": [107.0],
            "low": [103.0],
            "close": [106.5],
        }),
        pd.DataFrame({
            "open": [entry],
            "high": [106.2],
            "low": [98.0],
            "close": [99.0],
        }),
        pd.DataFrame({
            "open": [entry],
            "high": [106.2],
            "low": [103.0],
            "close": [106.1],
        }),
    ]
    forecast = {
        "entry_price": entry,
        "paths": paths,
        "summary": {
            "confidence_score": 0.9,
            "path_summary": {
                "terminal_close_mean": 120.0,
                "terminal_return_std": 0.001,
            },
        },
    }
    macro = MacroAssessment(
        event_type="None",
        expected_impact=0,
        confidence=1.0,
        blackout_active=False,
        scheduled_at=None,
        blackout_start=None,
        blackout_end=None,
    )
    bars = pd.DataFrame({
        "open": [100.0, 101.0, 103.0],
        "high": [102.0, 102.0, 107.0],
        "low": [99.0, 99.0, 103.0],
        "close": [101.0, 100.0, 106.0],
    })
    decision = evaluate_trade_setup(
        forecast,
        macro,
        bars,
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert decision.p_T == pytest.approx(1 / 3)
    assert decision.p_S == pytest.approx(1 / 3)
    assert decision.p_H == pytest.approx(1 / 3)
    assert decision.ev_net_fraction is not None
    assert decision.ev_unit == "fraction_of_entry_price"
    assert decision.se_mc is not None
    assert decision.p_T_wilson_lower_95 is not None


def test_trigger_demotes_amber_and_blocks_red_forecaster_health():
    from services.agents.macro_agent import MacroAssessment
    from services.agents.trigger_agent import evaluate_trade_setup

    entry = 106.0
    bars = pd.DataFrame({
        "open": [100.0, 101.0, 103.0],
        "high": [102.0, 102.0, 107.0],
        "low": [99.0, 99.0, 103.0],
        "close": [101.0, 100.0, 106.0],
    })
    macro = MacroAssessment(
        event_type="None",
        expected_impact=0,
        confidence=1.0,
        blackout_active=False,
        scheduled_at=None,
        blackout_start=None,
        blackout_end=None,
    )
    base = {
        "entry_price": entry,
        "summary": {
            "confidence_score": 0.9,
            "path_summary": {
                "terminal_close_mean": 120.0,
                "terminal_return_std": 0.001,
            },
        },
    }

    amber = evaluate_trade_setup(
        {**base, "health": {"state": "AMBER"}},
        macro,
        bars,
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )
    red = evaluate_trade_setup(
        {**base, "health": {"state": "RED"}},
        macro,
        bars,
        spread=0.01,
        commission=0.01,
        slippage=0.01,
        market_spread_normal=True,
        max_spread=0.05,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    assert amber.calibration_multiplier == pytest.approx(0.5)
    assert red.approved is False
    assert red.calibration_multiplier == 0
    assert "forecaster_health_red" in red.rejection_reasons


def test_forecaster_chunks_100_paths_with_a_hard_batch_bound(monkeypatch):
    from services import forecaster_service

    class Model:
        def to(self, device):
            return self

        def state_dict(self):
            return {"weight": torch.tensor([1.0])}

    class Tokenizer:
        def to(self, device):
            return self

        def state_dict(self):
            return {"weight": torch.tensor([2.0])}

    calls = []

    def fake_inference(*args, sample_count, pred_len, **kwargs):
        calls.append(sample_count)
        return np.zeros((1, sample_count, pred_len, 6), dtype=np.float32)

    monkeypatch.setattr(
        forecaster_service,
        "auto_regressive_inference",
        fake_inference,
    )
    bars = pd.DataFrame({
        "open": [99.0, 100.0, 101.0],
        "high": [100.0, 101.0, 102.0],
        "low": [98.0, 99.0, 100.0],
        "close": [99.5, 100.5, 101.5],
    })
    forecaster = KronosForecaster(
        Model(),
        Tokenizer(),
        device="cpu",
        max_context=8,
        n_paths=100,
        sample_chunk_size=16,
    )
    x_ts = pd.date_range("2025-01-01", periods=len(bars), freq="D")
    y_ts = pd.date_range("2025-01-04", periods=1, freq="D")

    result = forecaster.forecast(bars, x_ts, y_ts, pred_len=1)

    assert sum(calls) == 100
    assert max(calls) == 16
    assert len(result["paths"]) == 100


def test_forecaster_checkpoint_sha256_pins_are_enforced():
    class Model:
        def to(self, device):
            return self

        def state_dict(self):
            return {"weight": torch.tensor([1.0])}

    class Tokenizer:
        def to(self, device):
            return self

        def state_dict(self):
            return {"weight": torch.tensor([2.0])}

    model_hash = KronosForecaster._fingerprint_component(Model(), "model")
    tokenizer_hash = KronosForecaster._fingerprint_component(Tokenizer(), "tokenizer")
    forecaster = KronosForecaster(
        Model(),
        Tokenizer(),
        device="cpu",
        max_context=8,
        expected_model_sha256=model_hash,
        expected_tokenizer_sha256=tokenizer_hash,
    )
    assert forecaster.model_sha256 == model_hash
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        KronosForecaster(
            Model(),
            Tokenizer(),
            device="cpu",
            max_context=8,
            expected_model_sha256="0" * 64,
            expected_tokenizer_sha256=tokenizer_hash,
        )


def test_random_entry_baseline_is_seeded_and_uses_matching_exits():
    close = 100 * np.exp(np.cumsum(np.random.default_rng(12).normal(0, 0.003, 150)))
    frame = pd.DataFrame({
        "open": np.r_[close[0], close[:-1]],
        "high": close * 1.004,
        "low": close * 0.996,
        "close": close,
    })
    first = run_baselines(
        frame,
        seed=7,
        random_entries=12,
        random_permutations=5,
        max_hold_bars=4,
    )
    second = run_baselines(
        frame,
        seed=7,
        random_entries=12,
        random_permutations=5,
        max_hold_bars=4,
    )

    assert first == second
    assert first["always_flat"] == []
    assert len(first["random_entry"]) == 12
    assert len(first["random_entry_permutation_means"]) == 5
    assert {trade["exit_reason"] for trade in first["ema_trend"]} <= {
        "STOP", "TARGET", "TIME"
    }


def test_walk_forward_purges_and_freezes_fold_configs(tmp_path):
    folds = purged_walk_forward_splits(
        2000,
        n_splits=4,
        lookback=100,
        pred_len=20,
        embargo=120,
        config={"n_paths": 100, "bounds": {"risk": [0.25, 1.0]}},
    )
    assert len(folds) == 4
    assert all(fold.test_start - fold.train_end >= 120 for fold in folds)
    with pytest.raises(TypeError):
        folds[0].config["n_paths"] = 200
    with pytest.raises(TypeError):
        folds[0].config["bounds"]["risk"] = (0.5, 1.0)
    with pytest.raises(ValueError, match="at least"):
        purged_walk_forward_splits(
            2000,
            n_splits=4,
            lookback=100,
            pred_len=20,
            embargo=119,
        )

    row = TrialRegistry(tmp_path / "trials.jsonl").record(
        trial_id="trial-1",
        fold=folds[0],
        config={"n_paths": 100},
    )
    assert len(row["config_sha256"]) == 64


def test_report_includes_stress_grid_five_seed_and_historical_shocks():
    trades = [
        {
            "gross_pnl": 12.0,
            "spread_cost": 1.0,
            "stop_slippage_per_tick": 0.5,
            "net_pnl": 10.0,
            "mae": -0.02,
            "mfe": 0.04,
            "session": "London",
            "regime": "CALM",
        },
        {
            "gross_pnl": -4.0,
            "spread_cost": 1.0,
            "stop_slippage_per_tick": 0.5,
            "net_pnl": -5.0,
            "mae": -0.05,
            "mfe": 0.01,
            "session": "New York",
            "regime": "STRESSED",
        },
    ]
    report = build_report(
        [0.01, -0.005, 0.002, 0.004],
        trades=trades,
        bootstrap_iterations=50,
        shock_scenarios={"2020-crash-window": [-0.1, -0.05, 0.02]},
        seed_runner=lambda seed: [0.001 * (seed % 3 + 1), -0.0002, 0.0005],
        shock_frame=pd.DataFrame(
            {"close": np.linspace(100, 101, 10)},
            index=pd.date_range(
                "2020-02-20",
                periods=10,
                freq="D",
                tz="UTC",
            ),
        ),
        shock_replay=lambda sample: {"trades": len(sample)},
    )

    assert len(report["cost_stress_grid"]) == 9
    assert report["net_sharpe_block_bootstrap_95"] is not None
    assert report["session_breakdown"]["London"]["trades"] == 1
    assert report["average_mae"] == pytest.approx(-0.035)
    assert len(report["five_seed_sensitivity"]["runs"]) == 5
    assert report["historical_shock_scenarios"]["2020-crash-window"]["maximum_drawdown"] > 0
    assert report["historical_shock_replays"]["2020_covid_liquidation"]["status"] == "replayed"
    assert report["historical_shock_replays"]["2008_global_financial_crisis"]["status"] == "unavailable"
    shocks = historical_shock_report({"test": [-0.1, 0.03]})
    assert shocks["test"]["bars"] == 2


def test_health_monitor_demotes_and_recovers_with_wilson_coverage():
    monitor = ForecasterHealthMonitor(
        window_size=3,
        target_coverage=0.9,
        minimum_observations=3,
        recovery_observations=3,
    )
    for _ in range(3):
        monitor.update(
            covered=False,
            hit=False,
            predicted_return=0.01,
            actual_return=-0.01,
            probability_up=0.9,
        )
    assert monitor.summary()["state"] == "RED"
    assert monitor.summary()["coverage_wilson_95"] is not None
    assert monitor.summary()["reliability_ece"] is not None

    for index in range(5):
        monitor.update(
            covered=True,
            hit=True,
            predicted_return=0.01 + index * 0.001,
            actual_return=0.01 + index * 0.001,
            probability_up=0.9,
        )
    assert monitor.summary()["state"] == "GREEN"
    assert monitor.summary()["spearman_ic"] == pytest.approx(1.0)


def test_adaptive_conformal_coverage_tracks_monitor_state():
    calibrator = ConformalCalibrator(coverage=0.9)
    calibrator.set_adaptive_coverage("AMBER")
    assert calibrator.coverage == pytest.approx(0.925)
    calibrator.set_adaptive_coverage("RED")
    assert calibrator.coverage == pytest.approx(0.95)
    calibrator.set_adaptive_coverage("GREEN")
    assert calibrator.coverage == pytest.approx(0.9)


def test_open_stop_risk_alias_is_counted_once_in_portfolio_risk():
    gate = RiskGate(
        b"sprint-six-risk-secret-at-least-32-bytes",
        minimum_history=1,
    )
    context = RiskContext(
        equity=100_000,
        daily_pnl=0,
        peak_equity=100_000,
        open_positions=1,
        orders_last_minute=0,
        reference_price=100,
        now="2026-01-01T00:00:00Z",
        portfolio_returns=tuple([0.0] * 250),
        open_position_risk=100,
        open_risk_to_stop=100,
    )

    value_at_risk, expected_shortfall = gate._portfolio_var_es(context, 0)
    assert value_at_risk == pytest.approx(100)
    assert expected_shortfall == pytest.approx(100)


class _ParityTokenizer:
    def encode(self, values, *, half):
        batch, sequence = values.shape[:2]
        tokens = torch.zeros((batch, sequence), dtype=torch.long, device=values.device)
        return tokens, tokens.clone()

    def decode(self, tokens, *, half):
        first, second = tokens
        decoded = torch.zeros((*first.shape, 6), device=first.device)
        decoded[..., 0] = first.float()
        decoded[..., 1] = first.float() + 1
        decoded[..., 2] = first.float() - 1
        decoded[..., 3] = first.float()
        return decoded


class _ParityModel:
    def decode_s1(self, first, second, timestamps):
        logits = torch.zeros((*first.shape, 4), device=first.device)
        return logits, first.float().unsqueeze(-1)

    def decode_s2(self, context, first):
        return torch.zeros((*first.shape, 4), device=first.device)


def test_batched_sampler_terminal_return_distribution_matches_sequential_ks():
    tokenizer, model = _ParityTokenizer(), _ParityModel()
    x = torch.zeros((1, 2, 6))
    x_stamp = torch.zeros((1, 2, 4))
    y_stamp = torch.zeros((1, 2, 4))
    options = {
        "max_context": 4,
        "pred_len": 2,
        "top_p": 1.0,
        "sample_count": 1,
        "return_samples": True,
    }
    count = 1000
    torch.manual_seed(2026)
    sequential = np.asarray([
        auto_regressive_inference(
            tokenizer,
            model,
            x,
            x_stamp,
            y_stamp,
            **options,
        )[0, 0, -1, 0]
        for _ in range(count)
    ])
    torch.manual_seed(2026)
    batched = auto_regressive_inference(
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        **{**options, "sample_count": count},
    )[0, :, -1, 0]

    result = ks_2samp(sequential, batched)
    assert result.statistic < 0.1
    assert result.pvalue > 0.01
