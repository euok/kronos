import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from run_replay import (
    INITIAL_EQUITY,
    SYNTHETIC_SAMPLE_ROWS,
    _arguments,
    _load_pretrained_component,
    _replay_diagnostics,
    _replay_window_count,
    _load_risk_secret,
    _resolve_profile_settings,
    main,
    generate_synthetic_csv,
)
from services.replay.replay_runner import load_market_data
from services.strategy_profile import StrategyProfile


def test_synthetic_csv_generator_produces_default_replay_input(tmp_path):
    path = generate_synthetic_csv(tmp_path / "data" / "historical_prices.csv")

    raw = pd.read_csv(path)
    loaded = load_market_data(path)

    assert len(raw) == SYNTHETIC_SAMPLE_ROWS
    assert list(raw.columns) == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert len(loaded) >= 400 + 120
    assert loaded.index.is_monotonic_increasing
    assert "amount" in loaded.columns


def test_synthetic_csv_generator_contains_distinct_market_regimes(tmp_path):
    path = generate_synthetic_csv(tmp_path / "regimes.csv")
    frame = pd.read_csv(path)
    close_returns = np.log(frame["close"] / frame["close"].shift(1)).iloc[1:]
    up_end, range_end, pullback_end = (
        int(SYNTHETIC_SAMPLE_ROWS * fraction) for fraction in (0.35, 0.60, 0.80)
    )
    up = close_returns.iloc[: up_end - 1]
    ranging = close_returns.iloc[up_end - 1 : range_end - 1]
    pullback = close_returns.iloc[range_end - 1 : pullback_end - 1]
    recovery = close_returns.iloc[pullback_end - 1 :]

    assert up.mean() > 0
    assert abs(ranging.mean()) < up.mean()
    assert pullback.mean() < 0
    assert pullback.std() > ranging.std() * 2
    assert recovery.mean() > 0
    assert (frame["high"] > frame[["open", "close"]].max(axis=1)).all()
    assert (frame["low"] < frame[["open", "close"]].min(axis=1)).all()
    assert frame["volume"].nunique() > 100
    assert frame["volume"].iloc[range_end:pullback_end].median() > frame[
        "volume"
    ].iloc[up_end:range_end].median()


def test_replay_cli_exposes_bar_generation_and_stride_options():
    defaults = _arguments([])
    configured = _arguments(
        [
            "--bars",
            "1500",
            "--step",
            "8",
            "--regenerate",
            "--debug",
        ]
    )

    assert defaults.bars == SYNTHETIC_SAMPLE_ROWS == 2_000
    assert defaults.step == 5
    assert defaults.regenerate is False
    assert defaults.seed == 42
    assert defaults.max_data_age_seconds == 86_400
    assert configured.bars == 1_500
    assert configured.step == 8
    assert configured.regenerate is True
    assert configured.debug is True


def test_profile_settings_resolve_defaults_and_explicit_overrides():
    profile = StrategyProfile.load(
        Path(__file__).parents[1] / "config" / "profiles" / "xauusd_1d_v1.yaml"
    )
    args = _arguments([
        "--override",
        "n_paths=128",
        "--override",
        "volatility_target=0.02",
    ])

    settings, overrides = _resolve_profile_settings(args, profile)

    assert settings["lookback"] == profile.lookback
    assert settings["n_paths"] == 128
    assert settings["volatility_target"] == pytest.approx(0.02)
    assert overrides == ("n_paths=128", "volatility_target=0.02")


def test_profile_settings_reject_conflicting_or_unknown_overrides():
    profile = StrategyProfile.load(
        Path(__file__).parents[1] / "config" / "profiles" / "xauusd_1d_v1.yaml"
    )
    conflicting = _arguments(["--lookback", "500", "--override", "lookback=400"])
    with pytest.raises(ValueError, match="Conflicting"):
        _resolve_profile_settings(conflicting, profile)

    unknown = _arguments(["--override", "unsupported=1"])
    with pytest.raises(ValueError, match="Unsupported"):
        _resolve_profile_settings(unknown, profile)


def test_replay_window_count_uses_available_rows_and_stride():
    assert _replay_window_count(520, lookback=400, pred_len=120, stride=5) == 1
    assert _replay_window_count(2_000, lookback=400, pred_len=120, stride=5) == 297


def test_replay_diagnostics_summarize_only_requested_run(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    events = [
        {
            "run_id": "selected",
            "component": "A3",
            "event_type": "trigger_decision",
            "payload": {
                "proposal": None,
                "rejection_reasons": ["no_market_structure", "low_confidence"],
            },
        },
        {
            "run_id": "selected",
            "component": "A3",
            "event_type": "trigger_decision",
            "payload": {
                "proposal": None,
                "rejection_reasons": ["no_market_structure"],
            },
        },
        {
            "run_id": "selected",
            "component": "A4",
            "event_type": "risk_veto",
            "payload": {"rejection_reasons": ["trigger_not_approved"]},
        },
        {
            "run_id": "selected",
            "component": "A6",
            "event_type": "trade_outcome",
            "payload": {"pnl": 10.0},
        },
        {
            "run_id": "other",
            "component": "A4",
            "event_type": "risk_veto",
            "payload": {},
        },
    ]
    audit_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )

    summary = _replay_diagnostics(audit_path, "selected")

    setups_proposed, rejection_reasons, risk_vetoes, executed_trades = summary
    assert setups_proposed == 0
    assert rejection_reasons == {
        "no_market_structure": 2,
        "low_confidence": 1,
    }
    assert risk_vetoes == 1
    assert executed_trades == 1


def test_driver_requires_hmac_secret_when_not_configured(monkeypatch):
    monkeypatch.delenv("KRONOS_RISK_HMAC_KEY", raising=False)

    with pytest.raises(ValueError, match="is required"):
        _load_risk_secret("KRONOS_RISK_HMAC_KEY")


def test_driver_rejects_short_hmac_secret(monkeypatch):
    monkeypatch.setenv("KRONOS_RISK_HMAC_KEY", "too-short")

    with pytest.raises(ValueError, match="at least 32 bytes"):
        _load_risk_secret("KRONOS_RISK_HMAC_KEY")


def test_replay_startup_fails_before_model_loading_without_hmac_secret(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.delenv("KRONOS_RISK_HMAC_KEY", raising=False)
    data_path = tmp_path / "synthetic.csv"

    exit_code = main(
        [
            "--data",
            str(data_path),
            "--bars",
            "520",
            "--max-bars",
            "520",
        ]
    )

    assert exit_code == 1
    assert "KRONOS_RISK_HMAC_KEY is required" in capsys.readouterr().err


def test_mock_account_equity_for_driver_is_one_hundred_thousand():
    assert INITIAL_EQUITY == 100_000.0


def test_model_loader_uses_local_files_only_when_hub_cache_is_complete(
    monkeypatch, capsys
):
    import run_replay

    calls = []

    class FakeComponent:
        @classmethod
        def from_pretrained(cls, source, *, local_files_only):
            calls.append((source, local_files_only))
            return cls()

    monkeypatch.setattr(
        run_replay,
        "try_to_load_from_cache",
        lambda repo, filename: f"C:\\cache\\{filename}",
    )

    loaded = _load_pretrained_component(
        FakeComponent, "NeoQuasar/Kronos-small", "model"
    )

    assert isinstance(loaded, FakeComponent)
    assert calls == [("NeoQuasar/Kronos-small", True)]
    assert "Loaded model in" in capsys.readouterr().out


def test_model_loader_allows_download_when_hub_cache_is_incomplete(monkeypatch):
    import run_replay

    calls = []

    class FakeComponent:
        @classmethod
        def from_pretrained(cls, source, *, local_files_only):
            calls.append((source, local_files_only))
            return cls()

    monkeypatch.setattr(run_replay, "try_to_load_from_cache", lambda *_: None)

    _load_pretrained_component(FakeComponent, "NeoQuasar/Kronos-small", "model")

    assert calls == [("NeoQuasar/Kronos-small", False)]


def test_model_loader_reports_missing_pretrained_weights_explicitly():
    class MissingComponent:
        @classmethod
        def from_pretrained(cls, source, *, local_files_only):
            raise OSError("checkpoint missing")

    with pytest.raises(RuntimeError, match="required weights are absent"):
        _load_pretrained_component(MissingComponent, "missing/model", "model")
