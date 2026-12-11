"""Run the new mechanism's analytic tests in the licensed runtime."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from test_local_da_market import ContractTests, SolverTests

suite = unittest.TestSuite()
suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests))
suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(SolverTests))
result = unittest.TextTestRunner(verbosity=2).run(suite)
evidence = ROOT / "reports/local_da_clearing_2026-11-13/evidence"
evidence.mkdir(exist_ok=True)
(evidence / "unit_checks.json").write_text(json.dumps({
    "tests_run": result.testsRun, "failures": len(result.failures),
    "errors": len(result.errors), "passed": result.wasSuccessful()}, indent=2) + "\n", encoding="utf-8")
sys.exit(0 if result.wasSuccessful() else 1)
