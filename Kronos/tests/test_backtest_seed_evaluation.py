import pytest

from finetune.evaluate_backtest_seeds import summarize_seed_runs


def make_seed_metrics(offset):
    return {
        "last": {
            "excess_return_with_cost": {
                "annualized_return": 0.1 + offset,
                "information_ratio": 1.0 + offset,
            },
            "portfolio_return_with_cost": {
                "annualized_return": 0.2 + offset,
                "information_ratio": 1.5 + offset,
                "total_return": 0.05 + offset,
            },
        }
    }


def test_summarize_seed_runs_calculates_means_and_sample_standard_deviations():
    rows = summarize_seed_runs(
        [
            (11, make_seed_metrics(0.0)),
            (42, make_seed_metrics(0.1)),
        ]
    )

    assert len(rows) == 1
    result = rows[0]
    assert result["signal"] == "last"
    assert result["seeds"] == "11,42"
    assert result["annualized_excess_return_mean"] == pytest.approx(0.15)
    assert result["annualized_excess_return_std"] == pytest.approx(0.1 / 2**0.5)
    assert result["excess_information_ratio_mean"] == pytest.approx(1.05)
    assert result["annualized_sharpe_mean"] == pytest.approx(1.55)
    assert result["total_portfolio_return_mean"] == pytest.approx(0.1)


def test_summarize_seed_runs_reports_zero_std_for_single_seed():
    result = summarize_seed_runs([(100, make_seed_metrics(0.0))])[0]

    assert result["seed_count"] == 1
    assert result["annualized_excess_return_std"] == 0
