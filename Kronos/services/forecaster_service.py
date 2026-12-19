"""Kronos multi-path forecasting, calibration, and health-monitoring service."""

from __future__ import annotations

import hashlib
import math
import os
import random
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from model.kronos import auto_regressive_inference, calc_time_stamps


FEATURE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
PRICE_COLUMNS = ("open", "high", "low", "close")
TIME_COLUMNS = ("minute", "hour", "weekday", "day", "month")


def seed_generators(seed: int) -> None:
    """Seed Python, NumPy and PyTorch generators for repeatable forecast paths."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False


class ConformalCalibrator:
    """Rolling absolute-error calibration for forecast return intervals."""

    def __init__(self, coverage: float = 0.9, window_size: int = 1000) -> None:
        if not 0 < coverage < 1:
            raise ValueError("coverage must be between 0 and 1")
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.coverage = float(coverage)
        self.window_size = int(window_size)
        self._absolute_errors: dict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )

    @property
    def observation_count(self) -> int:
        """Return the number of residuals retained across forecast horizons."""
        return sum(len(errors) for errors in self._absolute_errors.values())

    def update(
        self,
        predicted_cumulative_returns: Sequence[float] | np.ndarray,
        actual_cumulative_returns: Sequence[float] | np.ndarray,
    ) -> None:
        """Add aligned historical forecast/actual cumulative-return errors."""
        predicted = np.asarray(predicted_cumulative_returns, dtype=float).reshape(-1)
        actual = np.asarray(actual_cumulative_returns, dtype=float).reshape(-1)
        if predicted.shape != actual.shape:
            raise ValueError("Predicted and actual cumulative returns must align")
        if predicted.size == 0:
            raise ValueError("At least one historical error is required")
        if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
            raise ValueError("Calibration returns must be finite")
        for horizon, error in enumerate(np.abs(actual - predicted), start=1):
            self._absolute_errors[horizon].append(float(error))

    def error_bounds(self, horizons: int) -> np.ndarray:
        """Return per-horizon finite-sample conformal error bounds."""
        if horizons < 1:
            raise ValueError("horizons must be positive")
        bounds = np.zeros(horizons, dtype=float)
        for horizon in range(1, horizons + 1):
            errors = self._absolute_errors.get(horizon)
            if not errors:
                continue
            ordered = np.sort(np.asarray(errors, dtype=float))
            rank = min(
                math.ceil((len(ordered) + 1) * self.coverage),
                len(ordered),
            )
            bounds[horizon - 1] = ordered[rank - 1]
        return bounds

    def adjust_quantiles(
        self,
        lower: Sequence[float] | np.ndarray,
        upper: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Widen lower/upper cumulative-return quantiles by calibration bounds."""
        lower_values = np.asarray(lower, dtype=float).reshape(-1)
        upper_values = np.asarray(upper, dtype=float).reshape(-1)
        if lower_values.shape != upper_values.shape:
            raise ValueError("Lower and upper quantile horizons must align")
        bounds = self.error_bounds(lower_values.size)
        return lower_values - bounds, upper_values + bounds


class ForecasterHealthMonitor:
    """Rolling stub for empirical interval coverage and directional hit rates."""

    def __init__(self, window_size: int = 1000) -> None:
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self._coverage: deque[bool] = deque(maxlen=window_size)
        self._hits: deque[bool] = deque(maxlen=window_size)

    def update(self, *, covered: bool, hit: bool) -> None:
        """Record whether an outcome was within its interval and direction was right."""
        self._coverage.append(bool(covered))
        self._hits.append(bool(hit))

    def summary(self) -> dict[str, float | int | None]:
        """Return rolling coverage and directional hit rates."""
        count = len(self._coverage)
        return {
            "observation_count": count,
            "rolling_coverage": (
                float(np.mean(self._coverage)) if count else None
            ),
            "rolling_hit_rate": (
                float(np.mean(self._hits)) if count else None
            ),
        }


def _coerce_paths(
    paths: Sequence[pd.DataFrame] | np.ndarray,
) -> tuple[np.ndarray, pd.Index]:
    if isinstance(paths, np.ndarray):
        path_values = np.asarray(paths, dtype=float)
        if path_values.ndim != 3 or path_values.shape[0] == 0:
            raise ValueError("paths must have shape (n_paths, pred_len, 4)")
        if path_values.shape[2] != len(PRICE_COLUMNS):
            raise ValueError("Array paths must contain open, high, low, close")
        index = pd.RangeIndex(path_values.shape[1], name="horizon")
    else:
        if not paths:
            raise ValueError("At least one forecast path is required")
        if not all(isinstance(path, pd.DataFrame) for path in paths):
            raise TypeError("Each forecast path must be a pandas DataFrame")
        first_index = paths[0].index
        if any(not path.index.equals(first_index) for path in paths[1:]):
            raise ValueError("All forecast paths must use the same timestamps")
        for path in paths:
            missing = set(PRICE_COLUMNS).difference(path.columns)
            if missing:
                raise ValueError(
                    f"Forecast path is missing OHLC columns: {sorted(missing)}"
                )
        path_values = np.stack(
            [
                path.loc[:, PRICE_COLUMNS].apply(pd.to_numeric, errors="raise").to_numpy(
                    dtype=float
                )
                for path in paths
            ]
        )
        index = first_index

    if not np.isfinite(path_values).all():
        raise ValueError("Forecast paths must contain only finite values")
    if (path_values[:, :, 2] > path_values[:, :, 1]).any():
        raise ValueError("Forecast candle lows cannot exceed highs")
    return path_values, index


def summarize_paths(
    paths: Sequence[pd.DataFrame] | np.ndarray,
    last_close: float,
    *,
    stop_loss_pct: float = 0.02,
    profit_target_pct: float = 0.04,
    calibrator: ConformalCalibrator | None = None,
) -> dict[str, Any]:
    """Summarize a distribution of OHLC paths into return and barrier metrics.

    Barriers are long-position levels relative to ``last_close``. If the stop
    and target are both crossed inside one candle, the stop is counted first,
    which is the conservative assumption when intrabar event order is unknown.
    """
    try:
        entry_price = float(last_close)
    except (TypeError, ValueError) as error:
        raise ValueError("last_close must be a finite positive number") from error
    if not np.isfinite(entry_price) or entry_price <= 0:
        raise ValueError("last_close must be a finite positive number")
    if not np.isfinite(stop_loss_pct) or not 0 < stop_loss_pct < 1:
        raise ValueError("stop_loss_pct must be between 0 and 1")
    if not np.isfinite(profit_target_pct) or profit_target_pct <= 0:
        raise ValueError("profit_target_pct must be positive")

    path_values, timestamps = _coerce_paths(paths)
    n_paths, pred_len, _ = path_values.shape
    opens = path_values[:, :, 0]
    highs = path_values[:, :, 1]
    lows = path_values[:, :, 2]
    closes = path_values[:, :, 3]
    cumulative_returns = closes / entry_price - 1

    raw_quantiles = {
        quantile: np.quantile(cumulative_returns, quantile / 100, axis=0)
        for quantile in (10, 50, 90)
    }
    calibrated_q10 = raw_quantiles[10]
    calibrated_q90 = raw_quantiles[90]
    calibration_bounds = np.zeros(pred_len, dtype=float)
    if calibrator is not None:
        calibrated_q10, calibrated_q90 = calibrator.adjust_quantiles(
            raw_quantiles[10], raw_quantiles[90]
        )
        calibration_bounds = calibrator.error_bounds(pred_len)

    terminal_returns = cumulative_returns[:, -1]
    upward_count = int(np.count_nonzero(terminal_returns > 0))
    downward_count = int(np.count_nonzero(terminal_returns < 0))
    unchanged_count = n_paths - upward_count - downward_count

    stop_price = entry_price * (1 - stop_loss_pct)
    target_price = entry_price * (1 + profit_target_pct)
    stop_hits = lows <= stop_price
    target_hits = highs >= target_price
    barrier_hits = stop_hits | target_hits
    has_barrier_hit = barrier_hits.any(axis=1)
    first_hit_indices = barrier_hits.argmax(axis=1)
    path_indices = np.arange(n_paths)
    stop_first = has_barrier_hit & stop_hits[path_indices, first_hit_indices]
    target_first = has_barrier_hit & ~stop_hits[path_indices, first_hit_indices]
    stop_first_count = int(np.count_nonzero(stop_first))
    target_first_count = int(np.count_nonzero(target_first))
    no_barrier_count = int(np.count_nonzero(~has_barrier_hit))

    horizon_rows = []
    for horizon in range(pred_len):
        horizon_returns = cumulative_returns[:, horizon]
        horizon_up = int(np.count_nonzero(horizon_returns > 0))
        horizon_down = int(np.count_nonzero(horizon_returns < 0))
        horizon_rows.append(
            {
                "horizon": horizon + 1,
                "timestamp": timestamps[horizon],
                "direction_probabilities": {
                    "up": horizon_up / n_paths,
                    "down": horizon_down / n_paths,
                    "unchanged": (n_paths - horizon_up - horizon_down) / n_paths,
                },
                "cumulative_return_quantiles": {
                    "q10": float(raw_quantiles[10][horizon]),
                    "q50": float(raw_quantiles[50][horizon]),
                    "q90": float(raw_quantiles[90][horizon]),
                },
                "calibrated_cumulative_return_interval": {
                    "lower": float(calibrated_q10[horizon]),
                    "upper": float(calibrated_q90[horizon]),
                    "error_bound": float(calibration_bounds[horizon]),
                },
                "expected_price_range": {
                    "mean_low": float(np.mean(lows[:, horizon])),
                    "mean_high": float(np.mean(highs[:, horizon])),
                    "mean_range": float(
                        np.mean(highs[:, horizon] - lows[:, horizon])
                    ),
                },
            }
        )

    return {
        "path_count": n_paths,
        "horizon_count": pred_len,
        "probability_up": upward_count / n_paths,
        "probability_down": downward_count / n_paths,
        "probability_unchanged": unchanged_count / n_paths,
        "barrier_probabilities": {
            "stop_loss_before_target": stop_first_count / n_paths,
            "profit_target_before_stop_loss": target_first_count / n_paths,
            "neither_hit": no_barrier_count / n_paths,
            "stop_loss_price": float(stop_price),
            "profit_target_price": float(target_price),
            "same_bar_policy": "conservative_stop_first",
        },
        "expected_terminal_price_range": {
            "mean_low": float(np.mean(lows[:, -1])),
            "mean_high": float(np.mean(highs[:, -1])),
            "mean_range": float(np.mean(highs[:, -1] - lows[:, -1])),
        },
        "terminal_return_dispersion": float(np.std(terminal_returns, ddof=0)),
        "confidence_score": float(
            1.0 / (1.0 + np.std(terminal_returns, ddof=0))
        ),
        "calibration_observation_count": (
            calibrator.observation_count if calibrator is not None else 0
        ),
        "horizons": horizon_rows,
        "path_summary": {
            "terminal_return_mean": float(np.mean(terminal_returns)),
            "terminal_return_std": float(np.std(terminal_returns, ddof=0)),
            "terminal_close_mean": float(np.mean(closes[:, -1])),
            "terminal_close_median": float(np.median(closes[:, -1])),
            "terminal_open_mean": float(np.mean(opens[:, -1])),
        },
    }


class KronosForecaster:
    """Run independent Kronos sampling passes and summarize OHLC forecast paths."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str | torch.device,
        max_context: int,
        n_paths: int = 30,
        *,
        clip: float = 5.0,
        calibrator: ConformalCalibrator | None = None,
        health_monitor: ForecasterHealthMonitor | None = None,
        seed: int = 42,
        model_identifier: str | None = None,
        tokenizer_identifier: str | None = None,
    ) -> None:
        if max_context < 1:
            raise ValueError("max_context must be positive")
        if n_paths < 1:
            raise ValueError("n_paths must be positive")
        if not np.isfinite(clip) or clip <= 0:
            raise ValueError("clip must be a finite positive value")
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_context = int(max_context)
        self.n_paths = int(n_paths)
        self.clip = float(clip)
        self.seed = seed
        self.model_identifier = model_identifier or type(model).__name__
        self.tokenizer_identifier = tokenizer_identifier or type(tokenizer).__name__
        self.calibrator = calibrator
        self.health_monitor = health_monitor or ForecasterHealthMonitor()

        seed_generators(self.seed)
        self.model.to(self.device)
        self.tokenizer.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()
        if hasattr(self.tokenizer, "eval"):
            self.tokenizer.eval()
        self._model_fingerprint = self._fingerprint_model()

    def set_seed(self, seed: int) -> None:
        """Reset the global sampling generators for a replay run."""
        seed_generators(seed)
        self.seed = seed

    @property
    def model_fingerprint(self) -> str:
        """SHA-256 fingerprint of model state names, shapes, dtypes, and weights."""
        return self._model_fingerprint

    @property
    def model_version(self) -> str:
        """Alias for the model weights fingerprint included in each forecast."""
        return self.model_fingerprint

    def _fingerprint_model(self) -> str:
        digest = hashlib.sha256()
        for component_name, component in (
            ("model", self.model),
            ("tokenizer", self.tokenizer),
        ):
            if not hasattr(component, "state_dict"):
                raise TypeError(
                    f"{component_name} must expose state_dict() for weight fingerprinting"
                )
            state = component.state_dict()
            if not state:
                raise ValueError(
                    f"{component_name} state_dict() is empty; cannot fingerprint weights"
                )
            digest.update(component_name.encode("ascii"))
            for name, value in sorted(state.items()):
                if isinstance(value, torch.Tensor):
                    tensor = (
                        value.detach()
                        .to(device="cpu")
                        .contiguous()
                        .clone(memory_format=torch.contiguous_format)
                    )
                    digest.update(name.encode("utf-8"))
                    digest.update(str(tensor.dtype).encode("ascii"))
                    digest.update(repr(tuple(tensor.shape)).encode("ascii"))
                    digest.update(bytes(tensor.untyped_storage()))
                else:
                    digest.update(name.encode("utf-8"))
                    digest.update(repr(value).encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _timestamps(values: Any, label: str, expected_length: int) -> pd.Series:
        try:
            timestamps = pd.Series(pd.to_datetime(values, errors="raise"))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must contain valid timestamps") from error
        if len(timestamps) != expected_length:
            raise ValueError(
                f"{label} has {len(timestamps)} timestamps; expected {expected_length}"
            )
        if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
            raise ValueError(f"{label} must be non-null and strictly increasing")
        if timestamps.duplicated().any():
            raise ValueError(f"{label} must not contain duplicate timestamps")
        return timestamps

    @staticmethod
    def _feature_frame(bars_df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(bars_df, pd.DataFrame) or bars_df.empty:
            raise ValueError("bars_df must be a non-empty pandas DataFrame")
        missing_prices = set(PRICE_COLUMNS).difference(bars_df.columns)
        if missing_prices:
            raise ValueError(
                f"bars_df is missing required price columns: {sorted(missing_prices)}"
            )

        features = bars_df.copy()
        for column in PRICE_COLUMNS:
            features[column] = pd.to_numeric(features[column], errors="raise")
        if "volume" not in features:
            features["volume"] = 0.0
        if "amount" not in features:
            features["amount"] = (
                features["volume"]
                * features.loc[:, PRICE_COLUMNS].mean(axis=1)
            )
        for column in FEATURE_COLUMNS:
            features[column] = pd.to_numeric(features[column], errors="raise")
        values = features.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("bars_df contains non-finite OHLCV features")
        if (values[:, 0:4] <= 0).any():
            raise ValueError("OHLC prices must be greater than zero")
        if (features["high"] < features[["open", "close"]].max(axis=1)).any():
            raise ValueError("Each high must be >= open and close")
        if (features["low"] > features[["open", "close"]].min(axis=1)).any():
            raise ValueError("Each low must be <= open and close")
        if (features["volume"] < 0).any() or (features["amount"] < 0).any():
            raise ValueError("volume and amount cannot be negative")
        return features.loc[:, FEATURE_COLUMNS]

    @staticmethod
    def _prediction_horizon(sampled: Any, pred_len: int) -> np.ndarray:
        """Normalize Kronos decoder outputs and retain only future forecast rows.

        ``auto_regressive_inference`` decodes a bounded context window, which
        can include historical rows when the lookback plus forecast exceeds
        ``max_context``. Its output therefore may be longer than ``pred_len``.
        The final ``pred_len`` rows correspond to the generated horizon.
        """
        values = np.asarray(sampled)
        if values.ndim == 3:
            if values.shape[0] != 1:
                raise ValueError(
                    "Kronos single-path inference must return batch size 1; "
                    f"received shape {values.shape}"
                )
            values = values[0]
        if values.ndim != 2 or values.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(
                "Kronos must return a 2D sequence with six OHLCV features; "
                f"received shape {values.shape}"
            )
        if values.shape[0] < pred_len:
            raise ValueError(
                "Kronos returned fewer sequence rows than the requested forecast "
                f"horizon: received {values.shape[0]}, expected at least {pred_len}"
            )
        return np.asarray(values[-pred_len:], dtype=np.float32)

    def forecast(
        self,
        bars_df: pd.DataFrame,
        x_ts: Any,
        y_ts: Any,
        pred_len: int,
        *,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        stop_loss_pct: float = 0.02,
        profit_target_pct: float = 0.04,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Generate independent stochastic forecasts and return paths plus stats."""
        if pred_len < 1:
            raise ValueError("pred_len must be positive")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if top_k < 0:
            raise ValueError("top_k cannot be negative")
        if not np.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        features = self._feature_frame(bars_df)
        x_timestamps = self._timestamps(x_ts, "x_ts", len(features))
        y_timestamps = self._timestamps(y_ts, "y_ts", pred_len)
        if y_timestamps.iloc[0] <= x_timestamps.iloc[-1]:
            raise ValueError("y_ts must begin after the last historical timestamp")

        x_values = features.to_numpy(dtype=np.float32)
        x_mean = x_values.mean(axis=0)
        x_std = x_values.std(axis=0)
        x_normalized = np.clip(
            (x_values - x_mean) / (x_std + 1e-5),
            -self.clip,
            self.clip,
        )
        x_time_features = calc_time_stamps(x_timestamps).loc[:, TIME_COLUMNS].to_numpy(
            dtype=np.float32
        )
        y_time_features = calc_time_stamps(y_timestamps).loc[:, TIME_COLUMNS].to_numpy(
            dtype=np.float32
        )

        x_tensor = torch.from_numpy(x_normalized[None, :, :]).to(self.device)
        x_stamp_tensor = torch.from_numpy(x_time_features[None, :, :]).to(self.device)
        y_stamp_tensor = torch.from_numpy(y_time_features[None, :, :]).to(self.device)
        encoded_context = None
        encode = getattr(self.tokenizer, "encode", None)
        if callable(encode):
            with torch.inference_mode():
                encoded_context = encode(
                    torch.clip(x_tensor, -self.clip, self.clip),
                    half=True,
                )

        forecast_index = pd.DatetimeIndex(y_timestamps)
        sampled_path_values = np.empty(
            (self.n_paths, pred_len, len(PRICE_COLUMNS)),
            dtype=np.float32,
        )
        sampled_paths: list[pd.DataFrame] = []
        with torch.inference_mode():
            for path_index in range(self.n_paths):
                inference_options = {}
                if encoded_context is not None:
                    inference_options["encoded_context"] = encoded_context
                sampled = auto_regressive_inference(
                    self.tokenizer,
                    self.model,
                    x_tensor,
                    x_stamp_tensor,
                    y_stamp_tensor,
                    max_context=self.max_context,
                    pred_len=pred_len,
                    clip=self.clip,
                    T=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    sample_count=1,
                    verbose=verbose,
                    **inference_options,
                )
                sampled_values = self._prediction_horizon(sampled, pred_len)
                denormalized = sampled_values * (x_std + 1e-5) + x_mean
                if not np.isfinite(denormalized).all():
                    raise ValueError("Kronos returned non-finite forecast values")
                prices = denormalized[:, : len(PRICE_COLUMNS)].copy()
                candle_highs = prices.max(axis=1)
                candle_lows = prices.min(axis=1)
                prices[:, 1] = candle_highs
                prices[:, 2] = candle_lows
                sampled_path_values[path_index] = prices
                path = pd.DataFrame(
                    prices,
                    columns=PRICE_COLUMNS,
                    index=forecast_index,
                )
                sampled_paths.append(path)

        summary = summarize_paths(
            sampled_path_values,
            last_close=float(features["close"].iloc[-1]),
            stop_loss_pct=stop_loss_pct,
            profit_target_pct=profit_target_pct,
            calibrator=self.calibrator,
        )
        for horizon, timestamp in zip(summary["horizons"], forecast_index):
            horizon["timestamp"] = timestamp
        return {
            "model_fingerprint": self.model_fingerprint,
            "model_version": self.model_version,
            "n_paths": self.n_paths,
            "pred_len": pred_len,
            "entry_price": float(features["close"].iloc[-1]),
            "paths": sampled_paths,
            "summary": summary,
            "health": self.health_monitor.summary(),
        }

    def record_outcome(
        self,
        forecast: dict[str, Any],
        actual_close: Sequence[float] | np.ndarray,
    ) -> None:
        """Update conformal errors and monitor from a realized close-price path."""
        actual = np.asarray(actual_close, dtype=float).reshape(-1)
        if not np.isfinite(actual).all() or (actual <= 0).any():
            raise ValueError("actual_close must contain finite positive prices")
        if actual.size != forecast["pred_len"]:
            raise ValueError("actual_close length must equal the forecast horizon")
        entry = float(forecast["entry_price"])
        actual_returns = actual / entry - 1
        median_returns = np.asarray(
            [
                horizon["cumulative_return_quantiles"]["q50"]
                for horizon in forecast["summary"]["horizons"]
            ],
            dtype=float,
        )
        lower = np.asarray(
            [
                horizon["calibrated_cumulative_return_interval"]["lower"]
                for horizon in forecast["summary"]["horizons"]
            ],
            dtype=float,
        )
        upper = np.asarray(
            [
                horizon["calibrated_cumulative_return_interval"]["upper"]
                for horizon in forecast["summary"]["horizons"]
            ],
            dtype=float,
        )
        if self.calibrator is not None:
            self.calibrator.update(median_returns, actual_returns)
        self.health_monitor.update(
            covered=bool((actual_returns >= lower).all() and (actual_returns <= upper).all()),
            hit=bool(np.sign(median_returns[-1]) == np.sign(actual_returns[-1])),
        )


__all__ = [
    "ConformalCalibrator",
    "ForecasterHealthMonitor",
    "KronosForecaster",
    "seed_generators",
    "summarize_paths",
]
