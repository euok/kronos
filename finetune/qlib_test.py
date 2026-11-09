from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "Kronos"
QLIB_TEST_PATH = PROJECT_ROOT / "finetune" / "qlib_test.py"
PROJECT_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

if not QLIB_TEST_PATH.is_file():
    raise FileNotFoundError(f"Qlib backtest script not found: {QLIB_TEST_PATH}")

python_executable = PROJECT_PYTHON if PROJECT_PYTHON.is_file() else Path(sys.executable)
subprocess.run(
    [str(python_executable), str(QLIB_TEST_PATH), *sys.argv[1:]],
    cwd=PROJECT_ROOT,
    check=True,
)

metrics_source = (
    PROJECT_ROOT
    / "outputs"
    / "backtest_results"
    / "finetune_backtest_demo"
    / "analysis_metrics.txt"
)
if metrics_source.is_file():
    metrics_destination = Path(__file__).resolve().parents[1] / "backtest_results" / "analysis_metrics.txt"
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(metrics_source, metrics_destination)
    print(f"Copied backtest metrics to {metrics_destination}")
