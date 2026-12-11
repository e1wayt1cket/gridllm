"""Audit that the v8 training reward and the reported KPI stay separate.

A training reward is not a payoff. The environment scores a window against the
fixed-375 reference arm; the reported `pi_ai`, `pi_baseline`, `delta_pi`,
`delta_pi_percent` and `p_delta_pi_positive` come from `counterfactual_eval`'s
paired day clear. A change that makes either side read the other collapses the
two and is refused here.

The check is structural: an import in either direction, or a KPI name inside a
training module. It does not run a clear and cannot prove the runtime values;
that is `counterfactual_eval`'s own paired test.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
KPI = "counterfactual_eval.py"
TRAINING = ("rl_da_env_v8.py", "rl_da_gate_v8.py", "train_local_da_v8.py")
KPI_NAMES = ("pi_ai", "pi_baseline", "delta_pi", "delta_pi_percent",
             "p_delta_pi_positive")
NO_TRAINING_IN_KPI = {"c2_reward", "daily_reward_b", "da_replay", "rl_da_env",
                      "rl_da_env_v8", "rl_da_gate_v8", "train_local_da_v8"}
NO_KPI_IN_TRAINING = {"counterfactual_eval"}


def imported(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def violations(kpi_imports: set, training_imports: set) -> dict:
    return {
        "kpi_reads_training": sorted(kpi_imports & NO_TRAINING_IN_KPI),
        "training_reads_kpi": sorted(training_imports & NO_KPI_IN_TRAINING),
    }


def audit(src: Path = SRC) -> dict:
    kpi_imports = imported(src / KPI)
    training_imports = set()
    for name in TRAINING:
        training_imports |= imported(src / name)
    bad = violations(kpi_imports, training_imports)
    kpi_text = (src / KPI).read_text(encoding="utf-8")
    training_text = "".join(
        (src / name).read_text(encoding="utf-8") for name in TRAINING)
    report = {
        "kpi_module": KPI,
        "training_modules": list(TRAINING),
        "kpi_imports_training": bad["kpi_reads_training"],
        "training_imports_kpi": bad["training_reads_kpi"],
        "kpi_defines_the_kpi_names": all(n in kpi_text for n in KPI_NAMES),
        "training_mentions_no_kpi_name": not any(
            n in training_text for n in KPI_NAMES),
        "kpi_reads_no_reward_baseline": "baseline_payoff" not in kpi_text,
    }
    report["ok"] = (not bad["kpi_reads_training"]
                    and not bad["training_reads_kpi"]
                    and report["kpi_defines_the_kpi_names"]
                    and report["training_mentions_no_kpi_name"]
                    and report["kpi_reads_no_reward_baseline"])
    return report


def main() -> int:
    report = audit()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
