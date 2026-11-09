"""Forward parent-folder pytest collection to the nested Kronos agent tests."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "Kronos"
PROJECT_TEST = PROJECT_ROOT / "tests" / "test_agents.py"
sys.path.insert(0, str(PROJECT_ROOT))

SPEC = spec_from_file_location("_kronos_agent_tests", PROJECT_TEST)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to load Kronos agent tests from {PROJECT_TEST}")

TEST_MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(TEST_MODULE)
globals().update(
    {
        name: getattr(TEST_MODULE, name)
        for name in dir(TEST_MODULE)
        if name.startswith("test_")
    }
)
