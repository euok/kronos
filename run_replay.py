"""Forward the workspace-root command to the Kronos project replay driver."""

from pathlib import Path
import runpy
import sys


PROJECT_ROOT = Path(__file__).resolve().parent / "Kronos"
PROJECT_DRIVER = PROJECT_ROOT / "run_replay.py"

if not PROJECT_DRIVER.is_file():
    raise FileNotFoundError(f"Kronos replay driver not found: {PROJECT_DRIVER}")

sys.path.insert(0, str(PROJECT_ROOT))
runpy.run_path(str(PROJECT_DRIVER), run_name="__main__")
