import hashlib
import json
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from research.report import binance_fee_slippage_stress_grid, build_report
from tools.fetch_binance_klines import (
    fetch_funding_chunked,
    fetch_klines_chunked,
    normalize_funding,
    normalize_klines,
    write_datasets,
)


def test_binance_kline_and_funding_normalization_qa_and_manifest(tmp_path):
    starts = [1767225600000, 1767225660000, 1767225720000]
    klines = [
        [starts[index], "2000", "2001", "1999", "2000.5", "10", "600", "20", "2", "5", "10"]
        for index in range(3)
    ]
    klines.append(
        [starts[1], "2000", "2001", "1999", "2000.5", "10", "600", "20", "2", "5", "10"]
    )
    funding = [
        {"fundingTime": 1767225600000, "fundingRate": "0.0001", "markPrice": "2000"},
        {"fundingTime": 1767254400000, "fundingRate": "0.0002", "markPrice": "2001"},
        {"fundingTime": 1767283200000, "fundingRate": "0.0003", "markPrice": "2002"},
    ]

    kline_frame, kline_qa = normalize_klines(klines)
    funding_frame, funding_qa = normalize_funding(funding)
    manifests = write_datasets(
        kline_frame,
        kline_qa,
        funding_frame,
        funding_qa,
        output_dir=tmp_path,
        interval="1m",
        source="fixture:test",
        kline_requests=0,
        funding_requests=0,
    )

    assert kline_qa["duplicate_count"] == 1
    assert kline_frame["timestamp"].is_monotonic_increasing
    assert str(kline_frame["timestamp"].dt.tz) == "UTC"
    assert kline_frame["timestamp"].iloc[0].isoformat().endswith("+00:00")
    assert funding_qa["gap_count"] == 0
    assert len(funding_frame) == 3
    kline_manifest = manifests["kline_manifest"]
    assert kline_manifest["instrument"] == "XAUUSDT"
    assert kline_manifest["timestamp_convention"] == "openTime_ms_start"
    assert kline_manifest["data_sha256"] == hashlib.sha256(
        (tmp_path / kline_manifest["data_file"]).read_bytes()
    ).hexdigest()
    assert kline_manifest["qa_sha256"] == hashlib.sha256(
        (tmp_path / kline_manifest["qa_file"]).read_bytes()
    ).hexdigest()


def test_daily_klines_use_the_requested_interval_for_gap_detection():
    day_ms = 24 * 60 * 60 * 1000
    rows = [
        [start, "2000", "2001", "1999", "2000.5", "10", "600", "20", "2", "5", "10"]
        for start in (1767225600000, 1767225600000 + day_ms, 1767225600000 + 2 * day_ms)
    ]

    _, qa = normalize_klines(rows, interval="1d")

    assert qa["gap_count"] == 0
    assert qa["gaps"] == []


@pytest.mark.parametrize("cadence_ms", [4 * 60 * 60 * 1000, 8 * 60 * 60 * 1000])
def test_funding_qa_accepts_four_and_eight_hour_cadence_with_jitter(cadence_ms):
    start = 1767225600000
    rows = [
        {"fundingTime": start + index * (cadence_ms + 13), "fundingRate": "0.0001"}
        for index in range(3)
    ]

    _, qa = normalize_funding(rows)

    assert qa["gap_count"] == 0
    assert qa["gaps"] == []


def test_funding_qa_reports_cadence_outside_jitter_tolerance():
    start = 1767225600000
    rows = [
        {"fundingTime": start, "fundingRate": "0.0001"},
        {"fundingTime": start + 4 * 60 * 60 * 1000 + 5001, "fundingRate": "0.0001"},
    ]

    _, qa = normalize_funding(rows)

    assert qa["gap_count"] == 1
    assert qa["gaps"][0]["observed_seconds"] == pytest.approx(14405.001)


def test_binance_fixture_cli_runs_with_no_network(tmp_path):
    from tools.fetch_binance_klines import main

    fixture = tmp_path / "binance.json"
    fixture.write_text(json.dumps({
        "klines": [
            [1767225600000, "2000", "2001", "1999", "2000.5", "10", "600", "20", "2", "5", "10"]
        ],
        "funding": [
            {"fundingTime": 1767225600000, "fundingRate": "0.0001", "markPrice": "2000"}
        ],
    }))

    assert main([
        "--fixture", str(fixture),
        "--interval", "1m",
        "--output-dir", str(tmp_path / "out"),
    ]) == 0
    assert (tmp_path / "out" / "XAUUSDT_1m_klines.parquet").is_file()
    assert (tmp_path / "out" / "XAUUSDT_funding.parquet").is_file()


def test_binance_fetchers_chunk_and_use_public_futures_endpoints():
    kline_calls = []
    funding_calls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

    def kline_opener(request, timeout):
        query = parse_qs(urlparse(request.full_url).query)
        kline_calls.append((request.full_url, query, timeout))
        return Response([
            [1767225600000, "2000", "2001", "1999", "2000.5", "10"]
        ])

    def funding_opener(request, timeout):
        query = parse_qs(urlparse(request.full_url).query)
        funding_calls.append((request.full_url, query, timeout))
        return Response([
            {"fundingTime": 1767225600000, "fundingRate": "0.0001"}
        ])

    kline_rows, kline_requests = fetch_klines_chunked(
        start_ms=1767225600000,
        end_ms=1767225660000,
        interval="1m",
        base_url="https://demo-fapi.binance.com",
        opener=kline_opener,
    )
    funding_rows, funding_requests = fetch_funding_chunked(
        start_ms=1767225600000,
        end_ms=1767225660000,
        base_url="https://demo-fapi.binance.com",
        opener=funding_opener,
    )

    assert kline_requests == 1
    assert funding_requests == 1
    assert kline_rows
    assert funding_rows
    assert "/fapi/v1/klines" in kline_calls[0][0]
    assert "/fapi/v1/fundingRate" in funding_calls[0][0]
    assert kline_calls[0][1]["symbol"] == ["XAUUSDT"]
    assert kline_calls[0][1]["interval"] == ["1m"]


def test_binance_fees_and_funding_stress_are_reported():
    trades = [{
        "gross_pnl": 10.0,
        "notional": 1000.0,
        "funding_session": "00:00 UTC",
        "session": "London",
        "regime": "CALM",
    }]
    grid = binance_fee_slippage_stress_grid(
        trades,
        taker_fee_bps=0.02,
        maker_fee_bps=0.02,
        funding_bps_per_8h=1.0,
        slippage_bps=(0.0, 1.0),
        funding_settlements=3,
    )
    report = build_report(
        [0.01, -0.005, 0.002],
        trades=trades,
        bootstrap_iterations=20,
        taker_fee_bps=0.02,
        maker_fee_bps=0.02,
        funding_bps_per_8h=1.0,
        funding_settlements=3,
    )

    assert len(grid) == 4
    assert grid[0]["net_pnl"] < 10.0
    assert report["funding_breakdown"]["00:00 UTC"]["trades"] == 1
    assert len(report["binance_fee_slippage_stress_grid"]) == 6


def test_binance_profile_bounds_include_fees_and_funding(tmp_path):
    from services.strategy_profile import StrategyProfile

    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(
        "\n".join([
            "name: test",
            "symbol: XAUUSDT",
            "timeframe: 5m",
            "lookback: 400",
            "pred_len: 120",
            "risk_window: 250",
            "n_paths: 100",
            "spread_bps: 1.0",
            "taker_fee_bps: 0.02",
            "maker_fee_bps: 0.02",
            "funding_drag_bps_per_8h: 0.5",
        ]),
        encoding="utf-8",
    )
    profile = StrategyProfile.load(profile_path)

    assert profile.symbol == "XAUUSDT"
    assert profile.taker_fee_bps == pytest.approx(0.02)
    assert profile.funding_drag_bps_per_8h == pytest.approx(0.5)


def test_binance_trigger_cost_includes_taker_maker_and_funding():
    from services.agents.macro_agent import MacroAssessment
    from services.agents.trigger_agent import evaluate_trade_setup

    entry = 106.0
    forecast = {
        "entry_price": entry,
        "summary": {
            "confidence_score": 0.9,
            "path_summary": {
                "terminal_close_mean": 120.0,
                "terminal_return_std": 0.001,
            },
        },
        "paths": [
            pd.DataFrame({
                "open": [entry],
                "high": [107.0],
                "low": [103.0],
                "close": [106.5],
            })
        ],
    }
    macro = MacroAssessment(
        event_type="None",
        expected_impact=0,
        confidence=1,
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
        commission=0.0,
        slippage=0.0,
        market_spread_normal=True,
        max_spread=0.05,
        pred_len=120,
        timeframe="1d",
        taker_fee_bps=0.02,
        maker_fee_bps=0.02,
        funding_drag_bps_per_8h=1.0,
        structure_options={"left_bars": 1, "right_bars": 1, "order_block_lookback": 2},
    )

    funding_settlements = 360
    expected = (
        0.01
        + entry * (0.02 + 0.02) / 10_000
        + entry * 1.0 / 10_000 * funding_settlements
    )
    assert decision.round_trip_cost == pytest.approx(expected)


@pytest.mark.parametrize(
    ("bad_fee", "message"),
    [(-0.01, "non-negative"), (float("inf"), "finite")],
)
def test_binance_fee_stress_rejects_invalid_costs(bad_fee, message):
    with pytest.raises(ValueError, match=message):
        binance_fee_slippage_stress_grid(
            [{"gross_pnl": 1, "notional": 100}],
            taker_fee_bps=bad_fee,
        )
