"""Evaluate naive-trend and GARCH baselines on the Kronos Qlib universe."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finetune.config import Config


LOGGER = logging.getLogger("baseline_eval")
TRADING_DAYS = 252
DEFAULT_PERIODS = {
    "covid_crash": ("2020-01-01", "2020-05-31"),
    "bull_2020": ("2020-06-01", "2020-09-20"),
}


@dataclass(frozen=True)
class GarchForecast:
    direction_score: float
    annualized_volatility: float


def load_pickle_close_panel(path: Path) -> pd.DataFrame:
    """Load Qlib's symbol-to-frame pickle into a datetime-by-symbol close panel."""
    with path.open("rb") as data_file:
        data: dict[str, pd.DataFrame] = pickle.load(data_file)

    close_series: dict[str, pd.Series] = {}
    for symbol, frame in data.items():
        if "close" not in frame.columns:
            raise ValueError(f"{symbol} has no 'close' column in {path}")
        index = pd.to_datetime(frame.index, errors="coerce")
        series = pd.Series(
            pd.to_numeric(frame["close"], errors="coerce").to_numpy(),
            index=index,
            name=str(symbol),
        ).dropna()
        close_series[str(symbol)] = series[~series.index.isna()]
    if not close_series:
        raise ValueError(f"No close-price series found in {path}")
    panel = pd.concat(close_series.values(), axis=1).sort_index()
    panel.index.name = "datetime"
    return panel.loc[:, ~panel.columns.duplicated()]


def load_csv_close_panel(path: Path) -> pd.DataFrame:
    """Load a close-price CSV with timestamps and an optional instrument column."""
    frame = pd.read_csv(path)
    timestamp_column = next(
        (name for name in ("timestamps", "timestamp", "datetime", "date") if name in frame),
        None,
    )
    if timestamp_column is None or "close" not in frame:
        raise ValueError(
            f"{path} must contain a timestamps/datetime/date column and a close column"
        )
    frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=[timestamp_column, "close"])
    if (frame["close"] <= 0).any():
        raise ValueError(f"{path} contains non-positive close prices")

    if "instrument" in frame.columns:
        panel = frame.pivot_table(
            index=timestamp_column,
            columns="instrument",
            values="close",
            aggfunc="last",
        )
    else:
        panel = frame.set_index(timestamp_column)[["close"]].rename(
            columns={"close": path.stem}
        )
    panel.index.name = "datetime"
    return panel.sort_index()


def load_qlib_close_panel(
    config: Config,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> pd.DataFrame:
    """Read raw daily close prices from the Qlib provider."""
    import qlib
    from qlib.config import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=config.qlib_data_path, region=REG_CN)
    instruments = D.instruments(config.instrument)
    feature_frame = D.features(
        instruments,
        ["$close"],
        start_time=start_time.strftime("%Y-%m-%d"),
        end_time=end_time.strftime("%Y-%m-%d"),
        freq="day",
    )
    if feature_frame.empty or "$close" not in feature_frame.columns:
        raise ValueError(
            f"Qlib returned no daily close data from {start_time.date()} "
            f"through {end_time.date()} for {config.instrument}"
        )
    close_panel = feature_frame["$close"].unstack(level="instrument")
    close_panel.index = pd.to_datetime(close_panel.index)
    close_panel.index.name = "datetime"
    close_panel.columns = close_panel.columns.astype(str)
    return close_panel.sort_index()


def load_qlib_benchmark_close(
    config: Config,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> pd.Series:
    """Load the Qlib index benchmark used by the Kronos backtest."""
    import qlib
    from qlib.config import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=config.qlib_data_path, region=REG_CN)
    feature_frame = D.features(
        [config.backtest_benchmark],
        ["$close"],
        start_time=start_time.strftime("%Y-%m-%d"),
        end_time=end_time.strftime("%Y-%m-%d"),
        freq="day",
    )
    if feature_frame.empty or "$close" not in feature_frame.columns:
        raise ValueError(
            f"Qlib returned no close data for benchmark {config.backtest_benchmark}"
        )
    benchmark_close = feature_frame["$close"].droplevel("instrument")
    benchmark_close.index = pd.to_datetime(benchmark_close.index)
    benchmark_close = benchmark_close.sort_index()
    return benchmark_close


def compute_log_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily log returns, rejecting invalid non-positive prices."""
    valid_prices = close.where(close > 0)
    if (close.notna() & close.le(0)).any().any():
        raise ValueError("Close prices must be positive before computing log returns")
    return np.log(valid_prices / valid_prices.shift(1))


def naive_trend_scores(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Return close-to-moving-average momentum scores using only past/current data."""
    if window < 2:
        raise ValueError("The trend window must be at least 2 bars")
    average = close.rolling(window=window, min_periods=window).mean()
    return close.div(average).sub(1.0)


def garch_forecast(
    returns: pd.Series,
    horizon: int = 10,
    minimum_observations: int = 126,
) -> GarchForecast | None:
    """Fit an AR(1)-GARCH(1,1) and forecast cumulative direction and volatility."""
    clean_returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean_returns) < minimum_observations:
        return None

    # Percentage scaling improves optimizer conditioning; outputs are rescaled below.
    model = arch_model(
        clean_returns.to_numpy() * 100,
        mean="AR",
        lags=1,
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False,
    )
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        fitted = model.fit(disp="off", show_warning=False)
    if fitted.convergence_flag != 0:
        raise RuntimeError(
            f"GARCH optimizer did not converge (flag {fitted.convergence_flag})"
        )
    for warning in caught_warnings:
        if issubclass(warning.category, ConvergenceWarning):
            LOGGER.warning("GARCH fit warning: %s", warning.message)

    forecast = fitted.forecast(horizon=horizon, reindex=False)
    mean_forecast = forecast.mean.iloc[-1].to_numpy(dtype=float) / 100
    variance_forecast = forecast.variance.iloc[-1].to_numpy(dtype=float) / 10_000
    cumulative_mean = float(mean_forecast.sum())
    cumulative_variance = float(variance_forecast.sum())
    if not np.isfinite(cumulative_variance) or cumulative_variance <= 0:
        raise ValueError("GARCH produced a non-positive or non-finite forecast variance")
    direction = cumulative_mean / np.sqrt(cumulative_variance)
    annualized_volatility = float(np.sqrt(variance_forecast[0] * TRADING_DAYS))
    return GarchForecast(direction, annualized_volatility)


def garch_signal_panels(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    train_window: int = 252,
    horizon: int = 10,
    minimum_observations: int = 126,
    refit_every: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build rolling GARCH direction and volatility panels for the signal dates."""
    if refit_every < 1:
        raise ValueError("refit_every must be positive")
    scores = pd.DataFrame(index=signal_dates, columns=close.columns, dtype=float)
    forecast_volatility = scores.copy()
    failures: list[str] = []
    attempted_fits = 0
    latest_forecasts: dict[str, GarchForecast] = {}
    last_refit_position: dict[str, int] = {}

    for position, date in enumerate(signal_dates):
        history = returns.loc[:date].tail(train_window)
        for symbol in close.columns:
            if (
                symbol in latest_forecasts
                and position - last_refit_position[symbol] < refit_every
            ):
                cached = latest_forecasts[symbol]
                scores.at[date, symbol] = cached.direction_score
                forecast_volatility.at[date, symbol] = cached.annualized_volatility
                continue
            series = history[symbol].dropna()
            if len(series) < minimum_observations:
                latest_forecasts.pop(symbol, None)
                last_refit_position.pop(symbol, None)
                continue
            attempted_fits += 1
            try:
                forecast = garch_forecast(
                    series,
                    horizon=horizon,
                    minimum_observations=minimum_observations,
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                failures.append(f"{symbol} {date.date()}: {error}")
                continue
            if forecast is not None:
                latest_forecasts[symbol] = forecast
                last_refit_position[symbol] = position
                scores.at[date, symbol] = forecast.direction_score
                forecast_volatility.at[date, symbol] = forecast.annualized_volatility

    diagnostics = {
        "attempted_fits": attempted_fits,
        "failed_fits": len(failures),
        "refit_every_bars": refit_every,
        "failure_examples": failures[:10],
    }
    if failures:
        LOGGER.warning(
            "%d/%d GARCH fits failed; examples: %s",
            len(failures),
            attempted_fits,
            " | ".join(failures[:5]),
        )
    return scores, forecast_volatility, diagnostics


def select_top_k_weights(scores: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Create equal-weight long-only portfolios from the top finite scores."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    weights = pd.DataFrame(0.0, index=scores.index, columns=scores.columns)
    for date, row in scores.iterrows():
        available = row.dropna()
        if available.empty:
            continue
        selected = available.nlargest(min(top_k, len(available))).index
        weights.loc[date, selected] = 1.0 / len(selected)
    return weights


def performance_metrics(
    net_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> dict[str, float]:
    """Compute compounded return, annualized Sharpe/IR, and drawdown metrics."""
    net_returns = net_returns.replace([np.inf, -np.inf], np.nan).dropna()
    aligned_benchmark = benchmark_returns.reindex(net_returns.index).fillna(0.0)
    if net_returns.empty:
        raise ValueError("No portfolio returns are available for the requested period")

    wealth = (1 + net_returns).cumprod()
    drawdown = wealth.div(wealth.cummax().clip(lower=1.0)).sub(1)
    daily_volatility = float(net_returns.std(ddof=1))
    active_returns = net_returns - aligned_benchmark
    active_volatility = float(active_returns.std(ddof=1))
    years = len(net_returns) / TRADING_DAYS
    total_return = float(wealth.iloc[-1] - 1)
    annualized_return = float((wealth.iloc[-1] ** (1 / years)) - 1) if years else 0.0
    return {
        "annualized_return": annualized_return,
        "annualized_excess_return": float(
            np.expm1(active_returns.mean() * TRADING_DAYS)
        ),
        "sharpe_ratio": (
            float(net_returns.mean() / daily_volatility * np.sqrt(TRADING_DAYS))
            if daily_volatility > 0
            else 0.0
        ),
        "information_ratio": (
            float(active_returns.mean() / active_volatility * np.sqrt(TRADING_DAYS))
            if active_volatility > 0
            else 0.0
        ),
        "max_drawdown": float(drawdown.min()),
        "total_return": total_return,
        "mean_daily_volatility": daily_volatility,
    }


def backtest_scores(
    scores: pd.DataFrame,
    simple_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    start_time: str,
    end_time: str,
    top_k: int,
    commission_bps: float,
    spread_bps: float,
    slippage_bps: float,
) -> tuple[dict[str, float], pd.Series]:
    """Simulate next-session Top-K returns with turnover-based trading costs."""
    if min(commission_bps, spread_bps, slippage_bps) < 0:
        raise ValueError("Transaction cost inputs must be non-negative")
    target_weights = select_top_k_weights(scores, top_k).shift(1)
    target_returns = simple_returns.reindex(target_weights.index)
    date_mask = (target_weights.index >= pd.Timestamp(start_time)) & (
        target_weights.index <= pd.Timestamp(end_time)
    )
    target_weights = target_weights.loc[date_mask]
    target_returns = target_returns.loc[date_mask]
    benchmark = benchmark_returns.reindex(target_weights.index)

    target_weights = target_weights.fillna(0.0)
    previous_weights = target_weights.shift(1, fill_value=0.0)
    turnover = (target_weights - previous_weights).abs().sum(axis=1)
    per_side_cost = (commission_bps + spread_bps / 2 + slippage_bps) / 10_000
    trading_cost = turnover * per_side_cost
    portfolio_gross = (target_weights * target_returns).sum(axis=1, min_count=1)
    net_returns = portfolio_gross.sub(trading_cost).dropna()

    metrics = performance_metrics(net_returns, benchmark)
    metrics["average_daily_turnover"] = float(turnover.reindex(net_returns.index).mean())
    metrics["total_trading_cost"] = float(trading_cost.reindex(net_returns.index).sum())
    metrics["commission_bps_per_side"] = float(commission_bps)
    metrics["quoted_spread_bps"] = float(spread_bps)
    metrics["slippage_bps_per_side"] = float(slippage_bps)
    return metrics, net_returns


def _report_date_range(report_path: Path) -> tuple[str, str] | None:
    if not report_path.exists():
        return None
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Date range: "):
            dates = line.removeprefix("Date range: ").split(" to ", maxsplit=1)
            if len(dates) == 2:
                return dates[0], dates[1]
    return None


def load_matching_kronos_metrics(
    results_dir: Path,
    start_time: str,
    end_time: str,
) -> list[dict[str, Any]]:
    """Read saved Kronos metrics whose text report matches the requested dates."""
    latest_by_signal: dict[str, tuple[float, dict[str, Any]]] = {}
    for metrics_path in sorted(results_dir.glob("*/metrics.json")):
        report_range = _report_date_range(metrics_path.with_name("analysis_metrics.txt"))
        if report_range != (start_time, end_time):
            continue
        with metrics_path.open(encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
        for signal_name in ("mean", "min"):
            signal_metrics = metrics.get(signal_name)
            if signal_metrics is None:
                continue
            portfolio = signal_metrics["portfolio_return_with_cost"]
            excess = signal_metrics["excess_return_with_cost"]
            row = {
                "period": f"{start_time}_to_{end_time}",
                "strategy": f"Kronos {signal_name}",
                "annualized_return": portfolio["annualized_return"],
                "annualized_excess_return": excess["annualized_return"],
                "sharpe_ratio": portfolio["information_ratio"],
                "information_ratio": excess["information_ratio"],
                "max_drawdown": portfolio["max_drawdown"],
                "source": str(metrics_path),
            }
            modified_at = metrics_path.stat().st_mtime
            previous = latest_by_signal.get(signal_name)
            if previous is None or modified_at > previous[0]:
                latest_by_signal[signal_name] = (modified_at, row)
    return [
        latest_by_signal[signal_name][1]
        for signal_name in ("mean", "min")
        if signal_name in latest_by_signal
    ]


def load_matching_kronos_universe(
    results_dir: Path,
    start_time: str,
    end_time: str,
) -> list[str] | None:
    """Load the sampled instruments from the latest Kronos run for this window."""
    matching_runs = []
    for metrics_path in results_dir.glob("*/metrics.json"):
        report_path = metrics_path.with_name("analysis_metrics.txt")
        if _report_date_range(report_path) == (start_time, end_time):
            matching_runs.append((metrics_path.stat().st_mtime, metrics_path))
    if not matching_runs:
        return None

    _, latest_metrics_path = max(matching_runs, key=lambda run: run[0])
    predictions_path = latest_metrics_path.with_name("predictions.pkl")
    if not predictions_path.exists():
        LOGGER.warning(
            "Matching Kronos metrics have no predictions pickle: %s",
            predictions_path,
        )
        return None
    with predictions_path.open("rb") as predictions_file:
        predictions = pickle.load(predictions_file)
    if not predictions:
        LOGGER.warning("Kronos predictions are empty: %s", predictions_path)
        return None
    reference = predictions.get("mean", next(iter(predictions.values())))
    if not isinstance(reference, pd.DataFrame):
        raise ValueError(f"Unexpected prediction format in {predictions_path}")
    symbols = sorted(str(symbol) for symbol in reference.columns)
    return symbols or None


def _load_panel_for_period(
    config: Config,
    data_path: Path,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    train_window: int,
    minimum_observations: int,
) -> pd.DataFrame:
    """Use a supplied split with enough warm-up; otherwise read raw Qlib."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if data_path.is_dir():
        data_path = data_path / "test_data.pkl"
    if data_path.suffix.lower() == ".csv":
        panel = load_csv_close_panel(data_path)
    elif data_path.suffix.lower() in {".pkl", ".pickle"}:
        panel = load_pickle_close_panel(data_path)
    else:
        raise ValueError(f"Unsupported dataset type: {data_path.suffix}")

    prior_rows = int((panel.index < start_time).sum())
    covers_end = panel.index.max() >= end_time - pd.Timedelta(days=5)
    if covers_end and prior_rows >= minimum_observations:
        return panel
    if data_path.suffix.lower() == ".csv":
        raise ValueError(
            f"{data_path} does not include the requested end date and "
            f"{minimum_observations} prior observations"
        )

    qlib_start = start_time - pd.Timedelta(days=max(train_window * 2, 365))
    LOGGER.info(
        "%s does not cover %s through %s with enough history; loading raw Qlib data",
        data_path,
        start_time.date(),
        end_time.date(),
    )
    return load_qlib_close_panel(config, qlib_start, end_time)


def eligible_instruments(
    close: pd.DataFrame,
    start_time: str,
    end_time: str,
    trend_window: int,
    minimum_observations: int,
) -> pd.Index:
    """Return instruments with sufficient pre-period history and in-period prices."""
    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)
    log_returns = compute_log_returns(close)
    pre_period_observations = log_returns.loc[log_returns.index < start].count()
    period_observations = log_returns.loc[start:end].count()
    trend_candidates = naive_trend_scores(close, trend_window).loc[
        start - pd.Timedelta(days=7) : end
    ].notna().any()
    return close.columns[
        (pre_period_observations >= minimum_observations)
        & (period_observations > 0)
        & trend_candidates
    ]


def evaluate_period(
    close: pd.DataFrame,
    period_name: str,
    start_time: str,
    end_time: str,
    config: Config,
    args: argparse.Namespace,
    benchmark_close: pd.Series | None = None,
    selected_symbols: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate the naive and GARCH signals, plus matching saved Kronos metrics."""
    close = close.sort_index().replace([np.inf, -np.inf], np.nan)
    close = close.loc[:, close.notna().any(axis=0)]
    if close.empty:
        raise ValueError(f"No close prices are available for {period_name}")

    eval_start = pd.Timestamp(start_time)
    eval_end = pd.Timestamp(end_time)
    eligible_symbols = (
        pd.Index(selected_symbols)
        if selected_symbols is not None
        else eligible_instruments(
            close,
            start_time,
            end_time,
            args.trend_window,
            args.minimum_observations,
        )
    )
    if len(eligible_symbols) == 0:
        raise ValueError(
            f"No instruments have at least {args.minimum_observations} prior "
            f"returns and valid prices in {period_name} ({start_time} to {end_time})"
        )
    close = close.loc[:, eligible_symbols]
    if args.max_symbols is not None and len(close.columns) > args.max_symbols:
        selected = np.random.default_rng(args.seed).choice(
            sorted(close.columns),
            size=args.max_symbols,
            replace=False,
        )
        close = close.loc[:, sorted(selected)]

    log_returns = compute_log_returns(close)
    simple_returns = np.expm1(log_returns)
    realized_volatility = log_returns.rolling(20, min_periods=20).std() * np.sqrt(
        TRADING_DAYS
    )
    if benchmark_close is None:
        benchmark_returns = simple_returns.mean(axis=1, skipna=True)
    else:
        benchmark_returns = np.expm1(
            np.log(benchmark_close / benchmark_close.shift(1))
        )
    eval_start = pd.Timestamp(start_time)
    eval_end = pd.Timestamp(end_time)
    signal_start_position = max(close.index.searchsorted(eval_start) - 1, 0)
    signal_dates = close.index[signal_start_position : close.index.searchsorted(eval_end)]
    if len(signal_dates) == 0:
        raise ValueError(f"No signal dates are available for {period_name}")

    rows = load_matching_kronos_metrics(
        Path(config.backtest_result_path),
        start_time,
        end_time,
    )
    baseline_runs: list[tuple[str, pd.DataFrame, pd.DataFrame | None, dict[str, Any]]] = []
    trend_scores = naive_trend_scores(close, args.trend_window).reindex(signal_dates)
    baseline_runs.append(("Naive trend", trend_scores, None, {}))

    garch_scores, garch_volatility, garch_diagnostics = garch_signal_panels(
        close,
        log_returns,
        signal_dates,
        train_window=args.train_window,
        horizon=args.horizon,
        minimum_observations=args.minimum_observations,
        refit_every=args.refit_every,
    )
    baseline_runs.append(
        ("GARCH(1,1)", garch_scores, garch_volatility, garch_diagnostics)
    )

    for strategy, scores, forecast_volatility, diagnostics in baseline_runs:
        metrics, _ = backtest_scores(
            scores,
            simple_returns,
            benchmark_returns,
            start_time,
            end_time,
            top_k=min(args.top_k, len(close.columns)),
            commission_bps=args.commission_bps,
            spread_bps=args.spread_bps,
            slippage_bps=args.slippage_bps,
        )
        eval_volatility = realized_volatility.loc[eval_start:eval_end]
        metrics["mean_realized_volatility"] = float(eval_volatility.stack().mean())
        mean_forecast_volatility = (
            float(forecast_volatility.loc[eval_start:eval_end].stack().mean())
            if forecast_volatility is not None
            and forecast_volatility.loc[eval_start:eval_end].stack().size
            else None
        )
        metrics["mean_forecast_volatility"] = mean_forecast_volatility
        metrics["symbol_count"] = int(len(close.columns))
        metrics["garch_diagnostics"] = diagnostics
        row = {
            "period": period_name,
            "strategy": strategy,
            **{
                key: value
                for key, value in metrics.items()
                if key != "garch_diagnostics"
            },
            "source": "Qlib baseline evaluation",
        }
        rows.append(row)

    diagnostics = {
        "period": period_name,
        "start_time": start_time,
        "end_time": end_time,
        "symbols": int(len(close.columns)),
        "garch": garch_diagnostics,
    }
    return rows, diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare rolling GARCH and naive trend baselines with Kronos."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        help="Qlib split directory, test_data.pkl, or a close-price CSV",
    )
    parser.add_argument(
        "--period",
        choices=("both", "covid_crash", "bull_2020"),
        default="both",
        help="Evaluation window(s); defaults to the 2020 crash and bull periods",
    )
    parser.add_argument("--max-symbols", type=int, default=80)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--train-window", type=int, default=252)
    parser.add_argument("--minimum-observations", type=int, default=126)
    parser.add_argument(
        "--refit-every",
        type=int,
        default=5,
        help="Refit each GARCH model every N trading bars and reuse forecasts between fits",
    )
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--trend-window", type=int, default=20)
    parser.add_argument("--commission-bps", type=float, default=10.0)
    parser.add_argument(
        "--spread-bps",
        type=float,
        default=10.0,
        help="Quoted full bid-ask spread; half is charged per traded side",
    )
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: outputs/backtest_results/baseline_eval)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.max_symbols is not None and args.max_symbols < 1:
        parser.error("--max-symbols must be positive")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.train_window < args.minimum_observations:
        parser.error("--train-window must be >= --minimum-observations")
    if args.minimum_observations < 20:
        parser.error("--minimum-observations must be at least 20")
    if args.refit_every < 1:
        parser.error("--refit-every must be positive")
    if args.horizon < 1 or args.trend_window < 2:
        parser.error("--horizon must be positive and --trend-window must be >= 2")
    if min(args.commission_bps, args.spread_bps, args.slippage_bps) < 0:
        parser.error("Transaction costs must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    config = Config()
    data_path = args.data_path or (Path(config.dataset_path) / "test_data.pkl")
    selected_periods = (
        DEFAULT_PERIODS
        if args.period == "both"
        else {args.period: DEFAULT_PERIODS[args.period]}
    )
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []

    period_ranges = list(selected_periods.values())
    panel = _load_panel_for_period(
        config,
        data_path,
        min(pd.Timestamp(start) for start, _ in period_ranges),
        max(pd.Timestamp(end) for _, end in period_ranges),
        args.train_window,
        args.minimum_observations,
    )
    benchmark_close = (
        load_qlib_benchmark_close(config, panel.index.min(), panel.index.max())
        if data_path.suffix.lower() != ".csv"
        else None
    )
    eligible_sets = [
        set(
            eligible_instruments(
                panel,
                start_time,
                end_time,
                args.trend_window,
                args.minimum_observations,
            )
        )
        for start_time, end_time in period_ranges
    ]
    common_symbols = sorted(set.intersection(*eligible_sets))
    if not common_symbols:
        raise ValueError(
            "No instruments have sufficient history and prices across all selected periods"
        )
    selected_count = min(args.max_symbols or len(common_symbols), len(common_symbols))
    fallback_symbols = sorted(
        np.random.default_rng(args.seed).choice(
            common_symbols,
            size=selected_count,
            replace=False,
        )
    )

    for period_name, (start_time, end_time) in selected_periods.items():
        kronos_universe = load_matching_kronos_universe(
            Path(config.backtest_result_path),
            start_time,
            end_time,
        )
        if kronos_universe is not None:
            missing_symbols = sorted(set(kronos_universe).difference(panel.columns))
            if missing_symbols:
                LOGGER.warning(
                    "Kronos universe includes %d symbols absent from baseline data; "
                    "examples: %s",
                    len(missing_symbols),
                    ", ".join(missing_symbols[:5]),
                )
            matching_symbols = sorted(
                set(kronos_universe).intersection(panel.columns)
            )
            if args.max_symbols is not None and len(matching_symbols) > args.max_symbols:
                matching_symbols = sorted(
                    np.random.default_rng(args.seed).choice(
                        matching_symbols,
                        size=args.max_symbols,
                        replace=False,
                    )
                )
            if matching_symbols:
                selected_symbols = matching_symbols
                LOGGER.info(
                    "Using %d instruments from matching Kronos run for %s",
                    len(selected_symbols),
                    period_name,
                )
            else:
                selected_symbols = fallback_symbols
        else:
            selected_symbols = fallback_symbols
            LOGGER.info(
                "Using %d shared eligible instruments across selected periods",
                len(selected_symbols),
            )
        period_rows, period_diagnostics = evaluate_period(
            panel,
            period_name,
            start_time,
            end_time,
            config,
            args,
            benchmark_close,
            selected_symbols,
        )
        rows.extend(period_rows)
        for row in period_rows:
            row.setdefault(
                "comparison_universe",
                "matching Kronos instruments"
                if kronos_universe is not None
                else "shared deterministic eligible sample",
            )
        diagnostics.append(period_diagnostics)

    output_dir = args.output_dir or (
        Path(config.backtest_result_path) / "baseline_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    csv_path = output_dir / "baseline_comparison.csv"
    summary.to_csv(csv_path, index=False)
    json_path = output_dir / "baseline_metrics.json"
    json_path.write_text(
        json.dumps(
            {"metrics": rows, "diagnostics": diagnostics},
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "period",
        "strategy",
        "annualized_return",
        "annualized_excess_return",
        "sharpe_ratio",
        "information_ratio",
        "max_drawdown",
    ]
    print(summary[display_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved baseline comparison CSV to {csv_path}")
    print(f"Saved baseline metrics and GARCH diagnostics to {json_path}")


if __name__ == "__main__":
    main()
