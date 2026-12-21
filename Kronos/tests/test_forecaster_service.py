import numpy as np
import pandas as pd
import pytest
import torch
import random

from services import forecaster_service
from services.forecaster_service import (
    ConformalCalibrator,
    ForecasterHealthMonitor,
    KronosForecaster,
    seed_generators,
    summarize_paths,
)


def make_path(closes, *, lows=None, highs=None):
    closes = np.asarray(closes, dtype=float)
    opens = closes.copy()
    lows = np.asarray(lows if lows is not None else closes - 0.25, dtype=float)
    highs = np.asarray(highs if highs is not None else closes + 0.25, dtype=float)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes},
        index=pd.date_range("2025-01-02", periods=len(closes), freq="D"),
    )


def make_bars():
    close = np.linspace(95, 100, 8)
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.linspace(1000, 1500, len(close)),
        }
    )


class MockModel:
    def __init__(self):
        self.weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

    def to(self, device):
        return self

    def eval(self):
        return self

    def state_dict(self):
        return {
            "weight": self.weight.detach(),
            "running_stat": torch.tensor(1.0),
        }


class MockTokenizer:
    def to(self, device):
        return self

    def eval(self):
        return self

    def state_dict(self):
        return {"tokenizer_weight": torch.tensor([3.0])}


def test_summarize_paths_returns_quantiles_direction_and_price_range():
    paths = [
        make_path([102.0, 104.0], lows=[101.0, 103.0], highs=[103.0, 105.0]),
        make_path([98.0, 96.0], lows=[97.0, 95.0], highs=[99.0, 97.0]),
        make_path([101.0, 103.0], lows=[100.0, 102.0], highs=[102.0, 104.0]),
    ]

    summary = summarize_paths(
        paths,
        last_close=100.0,
        stop_loss_pct=0.05,
        profit_target_pct=0.05,
    )

    assert summary["path_count"] == 3
    assert summary["probability_up"] == pytest.approx(2 / 3)
    assert summary["probability_down"] == pytest.approx(1 / 3)
    assert summary["probability_unchanged"] == 0
    assert len(summary["horizons"]) == 2
    assert summary["horizons"][1]["direction_probabilities"] == {
        "up": pytest.approx(2 / 3),
        "down": pytest.approx(1 / 3),
        "unchanged": 0.0,
    }
    assert summary["horizons"][1]["cumulative_return_quantiles"]["q10"] == pytest.approx(
        -0.026
    )
    assert summary["expected_terminal_price_range"]["mean_range"] == pytest.approx(2.0)
    assert 0 < summary["confidence_score"] <= 1


def test_summarize_paths_computes_stop_target_order_from_high_low():
    paths = [
        make_path([101, 102, 103], lows=[99, 101, 102], highs=[102, 104, 104]),
        make_path([99, 98, 97], lows=[97, 96, 95], highs=[101, 99, 98]),
        make_path([101, 102, 103], lows=[99, 101, 102], highs=[104, 103, 104]),
        make_path([100, 100, 100], lows=[99, 99, 99], highs=[101, 101, 101]),
    ]

    summary = summarize_paths(
        paths,
        last_close=100,
        stop_loss_pct=0.02,
        profit_target_pct=0.03,
    )

    barriers = summary["barrier_probabilities"]
    assert barriers["stop_loss_before_target"] == pytest.approx(0.25)
    assert barriers["profit_target_before_stop_loss"] == pytest.approx(0.5)
    assert barriers["neither_hit"] == pytest.approx(0.25)
    assert barriers["same_bar_policy"] == "conservative_stop_first"


def test_same_bar_stop_and_target_is_counted_as_stop_first():
    summary = summarize_paths(
        [make_path([100], lows=[97], highs=[105])],
        last_close=100,
        stop_loss_pct=0.02,
        profit_target_pct=0.03,
    )

    assert summary["barrier_probabilities"]["stop_loss_before_target"] == 1
    assert summary["barrier_probabilities"]["profit_target_before_stop_loss"] == 0


def test_conformal_calibrator_widens_quantile_bands():
    calibrator = ConformalCalibrator(coverage=0.8, window_size=20)
    calibrator.update([0.01, 0.02], [0.03, -0.01])

    lower, upper = calibrator.adjust_quantiles([-0.02, -0.03], [0.02, 0.03])

    np.testing.assert_allclose(lower, [-0.04, -0.06])
    np.testing.assert_allclose(upper, [0.04, 0.06])


def test_health_monitor_tracks_rolling_coverage_and_hit_rate():
    monitor = ForecasterHealthMonitor(window_size=2)
    assert monitor.summary()["rolling_coverage"] is None

    monitor.update(covered=True, hit=False)
    monitor.update(covered=False, hit=True)
    monitor.update(covered=True, hit=True)

    summary = monitor.summary()
    assert summary["observation_count"] == 2
    assert summary["rolling_coverage"] == 0.5
    assert summary["rolling_hit_rate"] == 1.0
    assert summary["state"] == "GREEN"


def test_seed_generators_repeat_python_numpy_and_torch_sequences():
    seed_generators(42)
    first = (random.random(), np.random.random(), torch.rand(1).item())

    seed_generators(42)
    second = (random.random(), np.random.random(), torch.rand(1).item())

    assert second == first


def test_forecast_runs_independent_single_path_samples(monkeypatch):
    calls = []

    def fake_inference(
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        max_context,
        pred_len,
        clip,
        T,
        top_k,
        top_p,
        sample_count,
        verbose,
        return_samples=False,
    ):
        calls.append(sample_count)
        forecast = np.zeros((1, sample_count, pred_len, 6), dtype=np.float32)
        for sample_index in range(sample_count):
            value = 0.1 * (sample_index + 1)
            forecast[0, sample_index, :, :4] = np.tile(
                [value, value * 2, 0.0, value],
                (pred_len, 1),
            )
        return forecast

    monkeypatch.setattr(forecaster_service, "auto_regressive_inference", fake_inference)
    model = MockModel()
    forecaster = KronosForecaster(
        model=model,
        tokenizer=MockTokenizer(),
        device="cpu",
        max_context=32,
        n_paths=3,
    )
    x_ts = pd.date_range("2025-01-01", periods=len(make_bars()), freq="D")
    y_ts = pd.date_range("2025-01-09", periods=4, freq="D")

    forecast = forecaster.forecast(make_bars(), x_ts, y_ts, pred_len=4)

    assert calls == [3]
    assert forecast["n_paths"] == 3
    assert len(forecast["paths"]) == 3
    assert all(list(path.columns) == ["open", "high", "low", "close"] for path in forecast["paths"])
    assert all(path.index.equals(y_ts) for path in forecast["paths"])
    assert forecast["summary"]["path_count"] == 3
    assert forecast["summary"] == summarize_paths(
        forecast["paths"],
        last_close=forecast["entry_price"],
    )
    assert forecast["model_fingerprint"] == forecaster.model_fingerprint
    assert len(forecast["model_fingerprint"]) == 64


def test_forecast_reuses_encoded_history_across_independent_paths(monkeypatch):
    class CountingTokenizer(MockTokenizer):
        def __init__(self):
            self.encoded_inputs = []

        def encode(self, values, *, half):
            self.encoded_inputs.append(values.clone())
            return object()

    tokenizer = CountingTokenizer()
    encoded_contexts = []

    def fake_inference(
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        max_context,
        pred_len,
        clip,
        T,
        top_k,
        top_p,
        sample_count,
        verbose,
        return_samples=False,
        encoded_context=None,
    ):
        encoded_contexts.append(encoded_context)
        return np.zeros((1, sample_count, pred_len, 6), dtype=np.float32)

    monkeypatch.setattr(
        forecaster_service,
        "auto_regressive_inference",
        fake_inference,
    )
    forecaster = KronosForecaster(
        MockModel(),
        tokenizer,
        device="cpu",
        max_context=32,
        n_paths=3,
    )
    x_ts = pd.date_range("2025-01-01", periods=len(make_bars()), freq="D")
    y_ts = pd.date_range("2025-01-09", periods=2, freq="D")

    forecast = forecaster.forecast(make_bars(), x_ts, y_ts, pred_len=2)

    assert len(tokenizer.encoded_inputs) == 1
    assert len(encoded_contexts) == 1
    assert len(forecast["paths"]) == 3


def test_cached_inference_context_preserves_seeded_samples():
    class Tokenizer:
        def encode(self, values, *, half):
            first = torch.remainder((values[:, :, 0] * 100).round().long(), 4)
            second = torch.remainder((values[:, :, 1] * 100).round().long(), 4)
            return first, second

        def decode(self, tokens, *, half):
            first, second = tokens
            return torch.stack(
                (
                    first,
                    second,
                    first + second,
                    first - second,
                    first * 0,
                    second * 0,
                ),
                dim=-1,
            ).float()

    class Model:
        def decode_s1(self, first, second, timestamps):
            batch, sequence = first.shape
            logits = torch.zeros(batch, sequence, 4)
            return logits, first.float().unsqueeze(-1)

        def decode_s2(self, context, first):
            batch, sequence = first.shape
            return torch.zeros(batch, sequence, 4)

    tokenizer = Tokenizer()
    model = Model()
    x = torch.tensor([[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
    x_stamp = torch.zeros(1, 3, 4)
    y_stamp = torch.zeros(1, 2, 4)
    options = {
        "max_context": 3,
        "pred_len": 2,
        "top_p": 1.0,
        "sample_count": 1,
    }

    torch.manual_seed(73)
    uncached = forecaster_service.auto_regressive_inference(
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        **options,
    )
    encoded_context = tokenizer.encode(torch.clip(x, -5.0, 5.0), half=True)
    torch.manual_seed(73)
    cached = forecaster_service.auto_regressive_inference(
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        encoded_context=encoded_context,
        **options,
    )

    np.testing.assert_array_equal(uncached, cached)


def test_forecast_repairs_inverted_predicted_candle_range(monkeypatch):
    bars = make_bars()
    forecaster = KronosForecaster(
        MockModel(),
        MockTokenizer(),
        device="cpu",
        max_context=16,
        n_paths=1,
    )
    feature_values = forecaster._feature_frame(bars).to_numpy(dtype=np.float32)
    desired_prices = np.asarray([[101.0, 99.0, 103.0, 102.0]], dtype=np.float32)
    normalized = np.zeros((1, 1, 6), dtype=np.float32)
    normalized[0, 0, :4] = (
        desired_prices[0] - feature_values.mean(axis=0)[:4]
    ) / (feature_values.std(axis=0)[:4] + 1e-5)
    monkeypatch.setattr(
        forecaster_service,
        "auto_regressive_inference",
        lambda *args, **kwargs: normalized,
    )
    x_ts = pd.date_range("2025-01-01", periods=len(bars), freq="D")
    y_ts = pd.date_range("2025-01-09", periods=1, freq="D")

    forecast = forecaster.forecast(bars, x_ts, y_ts, pred_len=1)
    candle = forecast["paths"][0].iloc[0]

    assert candle["open"] == pytest.approx(101.0)
    assert candle["close"] == pytest.approx(102.0)
    assert candle["high"] == pytest.approx(103.0)
    assert candle["low"] == pytest.approx(99.0)
    assert forecast["summary"]["path_count"] == 1


@pytest.mark.parametrize("with_batch_axis", [False, True])
def test_forecast_extracts_last_predicted_steps_from_full_context_sequence(
    monkeypatch, with_batch_axis
):
    bars = make_bars()
    pred_len = 3
    expected_forecast_features = np.asarray(
        [
            [0.2, 0.3, 0.1, 0.25, 0.4, 0.5],
            [0.4, 0.5, 0.2, 0.45, 0.6, 0.7],
            [0.6, 0.7, 0.3, 0.65, 0.8, 0.9],
        ],
        dtype=np.float32,
    )
    full_sequence = np.concatenate(
        (
            np.full((len(bars), 6), -4.0, dtype=np.float32),
            expected_forecast_features,
        ),
        axis=0,
    )

    def fake_inference(*args, **kwargs):
        return full_sequence[None, :, :] if with_batch_axis else full_sequence

    monkeypatch.setattr(
        forecaster_service,
        "auto_regressive_inference",
        fake_inference,
    )
    forecaster = KronosForecaster(
        MockModel(),
        MockTokenizer(),
        device="cpu",
        max_context=16,
        n_paths=1,
    )
    x_ts = pd.date_range("2025-01-01", periods=len(bars), freq="D")
    y_ts = pd.date_range("2025-01-09", periods=pred_len, freq="D")

    result = forecaster.forecast(bars, x_ts, y_ts, pred_len=pred_len)
    forecast_path = result["paths"][0]
    feature_values = forecaster._feature_frame(bars).to_numpy(dtype=np.float32)
    normalized_expected_prices = (
        expected_forecast_features[:, :4]
        * (feature_values.std(axis=0) + 1e-5)[:4]
        + feature_values.mean(axis=0)[:4]
    )

    assert forecast_path.index.equals(y_ts)
    assert forecast_path.shape == (pred_len, 4)
    np.testing.assert_allclose(
        forecast_path.to_numpy(),
        normalized_expected_prices,
        rtol=1e-6,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    ("sampled", "message"),
    [
        (np.zeros((2, 4, 6), dtype=np.float32), "batch size 1"),
        (np.zeros((3, 6), dtype=np.float32), "fewer sequence rows"),
        (np.zeros((4, 5), dtype=np.float32), "six OHLCV features"),
    ],
)
def test_prediction_horizon_rejects_ambiguous_or_incomplete_shapes(sampled, message):
    with pytest.raises(ValueError, match=message):
        KronosForecaster._prediction_horizon(sampled, pred_len=4)


def test_forecast_records_calibration_and_health_outcome(monkeypatch):
    def fake_inference(*args, **kwargs):
        return np.ones((1, kwargs["sample_count"], 2, 6), dtype=np.float32)

    monkeypatch.setattr(forecaster_service, "auto_regressive_inference", fake_inference)
    calibrator = ConformalCalibrator()
    monitor = ForecasterHealthMonitor()
    forecaster = KronosForecaster(
        MockModel(),
        MockTokenizer(),
        device="cpu",
        max_context=16,
        n_paths=2,
        calibrator=calibrator,
        health_monitor=monitor,
    )
    bars = make_bars()
    x_ts = pd.date_range("2025-01-01", periods=len(bars), freq="D")
    y_ts = pd.date_range("2025-01-09", periods=2, freq="D")
    result = forecaster.forecast(bars, x_ts, y_ts, pred_len=2)

    forecaster.record_outcome(result, [101, 102])

    assert calibrator.observation_count == 2
    assert monitor.summary()["observation_count"] == 1
    assert monitor.summary()["rolling_coverage"] in (0.0, 1.0)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda bars: bars.drop(columns="close"), "missing required price columns"),
        (lambda bars: bars.assign(close=np.nan), "non-finite"),
        (lambda bars: bars.assign(high=1), "high must be"),
    ],
)
def test_forecast_rejects_invalid_historical_bars(monkeypatch, mutate, message):
    monkeypatch.setattr(
        forecaster_service,
        "auto_regressive_inference",
        lambda *args, **kwargs: np.ones((1, 1, 6), dtype=np.float32),
    )
    forecaster = KronosForecaster(
        MockModel(), MockTokenizer(), device="cpu", max_context=16, n_paths=1
    )
    bars = mutate(make_bars())
    x_ts = pd.date_range("2025-01-01", periods=len(bars), freq="D")

    with pytest.raises(ValueError, match=message):
        forecaster.forecast(
            bars,
            x_ts,
            pd.date_range("2025-01-09", periods=1, freq="D"),
            pred_len=1,
        )
