import numpy as np
import pandas as pd
import pytest

from baselines.baseline_eval import (
    backtest_scores,
    compute_log_returns,
    garch_forecast,
    garch_signal_panels,
    load_matching_kronos_metrics,
    naive_trend_scores,
    performance_metrics,
    select_top_k_weights,
)


def test_log_returns_and_trend_scores_are_date_aligned():
    index = pd.date_range("2020-01-01", periods=30, freq="D")
    prices = pd.DataFrame({"AAA": np.arange(100.0, 130.0)}, index=index)

    log_returns = compute_log_returns(prices)
    scores = naive_trend_scores(prices, window=5)

    assert pd.isna(log_returns.iloc[0, 0])
    assert log_returns.iloc[1, 0] == pytest.approx(np.log(101 / 100))
    assert pd.isna(scores.iloc[3, 0])
    assert scores.iloc[4, 0] > 0


def test_top_k_weights_are_equal_weighted_and_handle_missing_scores():
    scores = pd.DataFrame(
        {"AAA": [1.0], "BBB": [3.0], "CCC": [np.nan]},
        index=pd.date_range("2020-01-01", periods=1),
    )

    weights = select_top_k_weights(scores, top_k=2)

    assert weights.iloc[0].to_dict() == {"AAA": 0.5, "BBB": 0.5, "CCC": 0.0}


def test_backtest_lags_signals_and_charges_turnover_costs():
    dates = pd.date_range("2020-01-01", periods=4)
    scores = pd.DataFrame(
        {"AAA": [2.0, 1.0, 0.0, -1.0], "BBB": [0.0, 2.0, 2.0, 3.0]},
        index=dates,
    )
    returns = pd.DataFrame(
        {"AAA": [0.0, 0.10, 0.0, 0.0], "BBB": [0.0, 0.0, 0.10, 0.0]},
        index=dates,
    )
    benchmark = returns.mean(axis=1)

    metrics, net_returns = backtest_scores(
        scores,
        returns,
        benchmark,
        "2020-01-02",
        "2020-01-04",
        top_k=1,
        commission_bps=0,
        spread_bps=0,
        slippage_bps=0,
    )

    assert net_returns.index.equals(dates[1:])
    assert net_returns.iloc[0] == pytest.approx(0.10)
    assert net_returns.iloc[1] == pytest.approx(0.10)
    assert metrics["total_trading_cost"] == 0


def test_performance_metrics_include_active_return_ratio_and_drawdown():
    strategy = pd.Series([-0.10, -0.02, 0.01, 0.0])
    benchmark = pd.Series([0.0, 0.0, 0.0, 0.0])

    metrics = performance_metrics(strategy, benchmark)

    assert metrics["annualized_return"] < 0
    assert metrics["information_ratio"] < 0
    assert metrics["max_drawdown"] == pytest.approx(-0.118)


def test_garch_forecasts_cumulative_direction_and_volatility():
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.0002, 0.01, size=160))

    forecast = garch_forecast(returns, horizon=5, minimum_observations=100)

    assert forecast is not None
    assert np.isfinite(forecast.direction_score)
    assert forecast.annualized_volatility > 0


def test_garch_refits_at_configured_interval(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=10)
    returns = pd.DataFrame({"AAA": np.full(10, 0.001)}, index=dates)
    calls = []

    def fake_forecast(series, horizon, minimum_observations):
        calls.append(series.index[-1])
        from baselines.baseline_eval import GarchForecast

        return GarchForecast(0.1, 0.2)

    monkeypatch.setattr("baselines.baseline_eval.garch_forecast", fake_forecast)
    scores, volatility, diagnostics = garch_signal_panels(
        close=pd.DataFrame({"AAA": np.full(10, 100.0)}, index=dates),
        returns=returns,
        signal_dates=dates,
        train_window=10,
        horizon=2,
        minimum_observations=5,
        refit_every=3,
    )

    assert len(calls) == 2
    assert scores["AAA"].iloc[4:].notna().all()
    assert volatility["AAA"].iloc[4:].eq(0.2).all()
    assert diagnostics["refit_every_bars"] == 3


def test_matching_kronos_metrics_requires_exact_window(tmp_path):
    results = tmp_path / "run"
    results.mkdir()
    (results / "analysis_metrics.txt").write_text(
        "Backtest performance metrics\n"
        "Date range: 2020-01-01 to 2020-05-31\n",
        encoding="utf-8",
    )
    (results / "metrics.json").write_text(
        """{
          "mean": {
            "portfolio_return_with_cost": {
              "annualized_return": 0.1,
              "information_ratio": 0.5,
              "max_drawdown": -0.2
            },
            "excess_return_with_cost": {
              "annualized_return": 0.02,
              "information_ratio": 0.3
            }
          }
        }""",
        encoding="utf-8",
    )

    matched = load_matching_kronos_metrics(
        tmp_path, "2020-01-01", "2020-05-31"
    )
    unmatched = load_matching_kronos_metrics(
        tmp_path, "2020-06-01", "2020-09-20"
    )

    assert len(matched) == 1
    assert matched[0]["strategy"] == "Kronos mean"
    assert matched[0]["annualized_return"] == 0.1
    assert unmatched == []


def test_load_matching_kronos_universe_uses_saved_prediction_columns(tmp_path):
    results = tmp_path / "run"
    results.mkdir()
    (results / "analysis_metrics.txt").write_text(
        "Date range: 2020-01-01 to 2020-05-31\n",
        encoding="utf-8",
    )
    (results / "metrics.json").write_text("{}", encoding="utf-8")
    with (results / "predictions.pkl").open("wb") as prediction_file:
        import pickle

        pickle.dump(
            {"mean": pd.DataFrame({"SZ000001": [1.0], "SH600000": [2.0]})},
            prediction_file,
        )

    from baselines.baseline_eval import load_matching_kronos_universe

    symbols = load_matching_kronos_universe(
        tmp_path, "2020-01-01", "2020-05-31"
    )

    assert symbols == ["SH600000", "SZ000001"]
