import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKTEST_SCRIPT = Path(__file__).with_name("qlib_test.py")
FINETUNE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FINETUNE_DIR))
from config import Config


METRIC_FIELDS = {
    "annualized_excess_return": ("excess_return_with_cost", "annualized_return"),
    "excess_information_ratio": ("excess_return_with_cost", "information_ratio"),
    "annualized_sharpe": ("portfolio_return_with_cost", "information_ratio"),
    "annualized_portfolio_return": ("portfolio_return_with_cost", "annualized_return"),
    "total_portfolio_return": ("portfolio_return_with_cost", "total_return"),
}


def summarize_seed_runs(seed_runs: list[tuple[int, dict]]) -> list[dict[str, object]]:
    """Return per-signal means and sample standard deviations across seeds."""
    signal_names = sorted(set.intersection(*(set(metrics) for _, metrics in seed_runs)))
    summaries = []
    for signal_name in signal_names:
        summary: dict[str, object] = {
            "signal": signal_name,
            "seed_count": len(seed_runs),
            "seeds": ",".join(str(seed) for seed, _ in seed_runs),
        }
        for output_name, (section, metric_name) in METRIC_FIELDS.items():
            values = [
                float(metrics[signal_name][section][metric_name])
                for _, metrics in seed_runs
            ]
            summary[f"{output_name}_mean"] = statistics.fmean(values)
            summary[f"{output_name}_std"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
        summaries.append(summary)
    return summaries


def main() -> None:
    config = Config()
    parser = argparse.ArgumentParser(
        description="Run repeated Kronos backtests and summarize seed variability."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[11, 42, 100, 2025, 8675309],
        help="Random seeds to evaluate (default: five independent runs)",
    )
    parser.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    parser.add_argument("--max-symbols", type=int, default=50)
    parser.add_argument("--backtest-start", default="2020-06-01")
    parser.add_argument("--backtest-end", default="2020-09-20")
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument(
        "--tokenizer-path",
        default=config.pretrained_tokenizer_path,
        help="Local tokenizer path or Hugging Face model name",
    )
    parser.add_argument(
        "--model-path",
        default=config.pretrained_predictor_path,
        help="Local predictor path or Hugging Face model name",
    )
    parser.add_argument(
        "--result-name-prefix",
        default="pretrained_seed_evaluation",
        help="Prefix used for per-seed result folders",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        help="CSV output path (default: outputs/backtest_results/seed_evaluation/summary.csv)",
    )
    args = parser.parse_args()

    if not args.seeds:
        parser.error("Provide at least one seed.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    if args.max_symbols < config.backtest_n_symbol_hold:
        parser.error(
            f"--max-symbols must be at least {config.backtest_n_symbol_hold}."
        )
    if args.sample_count < 1:
        parser.error("--sample-count must be positive.")
    if args.backtest_start > args.backtest_end:
        parser.error("--backtest-start must not be after --backtest-end.")

    seed_runs = []
    for seed in args.seeds:
        result_name = f"{args.result_name_prefix}_seed_{seed}"
        command = [
            sys.executable,
            str(BACKTEST_SCRIPT),
            "--device",
            args.device,
            "--tokenizer-path",
            args.tokenizer_path,
            "--model-path",
            args.model_path,
            "--max-symbols",
            str(args.max_symbols),
            "--backtest-start",
            args.backtest_start,
            "--backtest-end",
            args.backtest_end,
            "--sample-count",
            str(args.sample_count),
            "--seed",
            str(seed),
            "--result-name",
            result_name,
        ]
        print(f"\n=== Running backtest for seed {seed} ===", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

        metrics_path = (
            Path(config.backtest_result_path) / result_name / "metrics.json"
        )
        with metrics_path.open(encoding="utf-8") as metrics_file:
            seed_runs.append((seed, json.load(metrics_file)))

    summaries = summarize_seed_runs(seed_runs)
    summary_path = args.summary_path or (
        Path(config.backtest_result_path) / "seed_evaluation" / "summary.csv"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nSeed summary (mean and sample standard deviation):")
    for summary in summaries:
        print(
            f"{summary['signal']:>4}: "
            f"annualized excess return="
            f"{summary['annualized_excess_return_mean']:.4%} "
            f"± {summary['annualized_excess_return_std']:.4%}, "
            f"excess information ratio="
            f"{summary['excess_information_ratio_mean']:.4f} "
            f"± {summary['excess_information_ratio_std']:.4f}, "
            f"annualized Sharpe="
            f"{summary['annualized_sharpe_mean']:.4f} "
            f"± {summary['annualized_sharpe_std']:.4f}, "
            f"total return="
            f"{summary['total_portfolio_return_mean']:.4%} "
            f"± {summary['total_portfolio_return_std']:.4%}"
        )
    print(f"Saved seed summary to {summary_path}")


if __name__ == "__main__":
    main()
