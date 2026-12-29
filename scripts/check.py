"""Compile all modules in memory and run the synthetic suite."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run Python without optimization so fixture assertions are active.")
for name in ("src", "scripts", "experiments"):
    sys.path.insert(0, str(ROOT / name))

if __name__ == "__main__":
    for folder in ("src", "scripts", "experiments", "tests"):
        for path in (ROOT / folder).glob("*.py"):
            compile(path.read_bytes(), path.name, "exec")
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py")
    if not suite.countTestCases():
        raise RuntimeError("No tests discovered")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
