"""The training reward and the reported KPI are separate code paths."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import audit_reward_separation_v8 as audit_mod  # noqa: E402


def test_the_two_paths_do_not_import_each_other():
    report = audit_mod.audit()
    assert report["ok"] is True, json.dumps(report, indent=2)


def test_a_training_import_in_the_kpi_path_is_flagged():
    bad = audit_mod.violations({"rl_da_env_v8"}, set())
    assert bad["kpi_reads_training"] == ["rl_da_env_v8"]


def test_a_kpi_import_in_the_training_path_is_flagged():
    bad = audit_mod.violations(set(), {"counterfactual_eval"})
    assert bad["training_reads_kpi"] == ["counterfactual_eval"]


def test_the_audit_is_a_runnable_command():
    result = audit_mod.main()
    assert result == 0
