from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "Kronos"
EXAMPLE_PATH = PROJECT_ROOT / "examples" / "prediction_example.py"
PROJECT_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

if not EXAMPLE_PATH.is_file():
    raise FileNotFoundError(f"Forecast example not found: {EXAMPLE_PATH}")

python_executable = PROJECT_PYTHON if PROJECT_PYTHON.is_file() else Path(sys.executable)
subprocess.run(
    [str(python_executable), str(EXAMPLE_PATH)],
    cwd=PROJECT_ROOT,
    check=True,
)
