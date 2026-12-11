"""Run operating-condition tests without the unrelated legacy pytest bootstrap."""

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("operating_tests", ROOT / "tests/test_local_da_operating.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(module))
from run_local_da import write_json
write_json(Path(__file__).parent / "test_results.json",
           {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
            "passed": result.wasSuccessful()})
sys.exit(0 if result.wasSuccessful() else 1)
