import pandas as pd

from run_replay import (
    INITIAL_EQUITY,
    SYNTHETIC_SAMPLE_ROWS,
    _load_pretrained_component,
    _load_risk_secret,
    generate_synthetic_csv,
)
from services.replay.replay_runner import load_market_data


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


def test_driver_uses_ephemeral_hmac_secret_when_not_configured(monkeypatch, capsys):
    monkeypatch.delenv("KRONOS_RISK_HMAC_KEY", raising=False)

    secret = _load_risk_secret("KRONOS_RISK_HMAC_KEY")

    assert len(secret) == 32
    assert "temporary process-local HMAC key" in capsys.readouterr().out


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
