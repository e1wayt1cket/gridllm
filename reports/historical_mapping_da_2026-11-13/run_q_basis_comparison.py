"""Compare the historical power-factor assumption on the same real P curves."""

from dataclasses import replace
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from local_da_accounting import settle_day
from local_da_operating import OperatingRules, build_historical_day, clear_operating_day, support_day
from run_historical_da import case_summary
from run_local_da import archive_result, sha, write_json


def main():
    task = Path(__file__).resolve().parent
    output = task / "historical_pf_evidence"
    output.mkdir(exist_ok=False)
    config_path = ROOT / "config/scenarios.yaml"
    text = config_path.read_text(encoding="utf-8")
    block = re.search(r"^  typical_day_industry_subset:\s*\n(.*?)(?=^  [a-zA-Z_][a-zA-Z_0-9]*:|\Z)",
                      text, re.MULTILINE | re.DOTALL)
    if block is None:
        raise ValueError("The historical subset scenario must exist")
    values = re.findall(r"^    load_power_factor:\s*([0-9.]+)", block.group(1), re.MULTILINE)
    if len(values) != 1:
        raise ValueError("The historical power factor must have one explicit declaration")
    pf = float(values[0])
    if not 0 < pf <= 1:
        raise ValueError("Invalid historical power factor")
    day, context, mapping = build_historical_day()
    day = replace(day, reactive_load_mvar=day.active_load_mw * np.tan(np.arccos(pf)))
    context.update(q_basis="Historical typical_day_industry_subset uniform power factor, not measured Q",
                   load_power_factor=pf, q_peak_mvar=float(day.reactive_load_mvar.sum(axis=1).max()),
                   original_native_q_probe="../evidence", q_assumption_only_comparison=True)
    write_json(output / "context.json", context)
    write_json(output / "historical_source_mapping.json", mapping)
    np.savez_compressed(output / "loads.npz", active_load_mw=day.active_load_mw,
                        reactive_load_mvar=day.reactive_load_mvar)
    summaries = []
    for name in ["full_q0", "full_qbounded", "emergency_q0", "emergency_qbounded"]:
        rules = OperatingRules(allow_emergency_shedding=name.startswith("emergency"),
                               bounded_reactive_support=name.endswith("qbounded"))
        print(f"Starting historical_pf {name}", flush=True)
        result = clear_operating_day(day, rules, seconds=120,
                                     log_path=output / f"{name}.log", price_probes=name == "full_qbounded")
        archive_result(output / name, result)
        if result["qualified_for_settlement"]:
            supplied, _ = support_day(day, rules)
            write_json(output / f"{name}_settlement.json",
                       settle_day(supplied, result, inventory_price_cny_mwh=float(day.external_price_cny_mwh[-1])))
        summary = case_summary(name, day, result)
        summaries.append(summary)
        write_json(output / "summary.json", {"context": context, "cases": summaries,
                                             "q_assumption_only_comparison": True})
        print({key: value for key, value in summary.items() if key != "audit"}, flush=True)
    inputs = [Path(__file__), config_path, ROOT / "src/local_da_operating.py",
              ROOT / "src/run_historical_da.py", ROOT / "src/local_da_clearing.py",
              ROOT / "src/local_da_accounting.py", ROOT / "src/run_local_da.py",
              ROOT / "src/local_da_contracts.py", ROOT / "src/grid.py",
              ROOT / "data/processed/industry_meter_bus_map_v2.csv",
              ROOT / "reports/multi_user_load_2026-11-13/evidence/bus_active_load_mw.npz"]
    write_json(output / "manifest.json", {"inputs": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
               "outputs": {p.name: sha(p) for p in output.iterdir() if p.is_file()}, "diagnostic_only": True})


if __name__ == "__main__":
    main()
