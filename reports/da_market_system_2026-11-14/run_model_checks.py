"""Run analytic model checks without importing legacy pytest fixtures."""

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
spec=importlib.util.spec_from_file_location("system_tests",ROOT/"tests/test_da_market_system.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(module))
from run_local_da import write_json
write_json(Path(__file__).parent/"model_tests.json",{"tests_run":result.testsRun,
           "failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()})
sys.exit(0 if result.wasSuccessful() else 1)
