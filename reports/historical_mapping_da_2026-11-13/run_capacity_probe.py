"""Quantify one declared terminal-bus reactive-capacity diagnostic."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandapower as pp
import pandapower.networks as networks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from local_da_contracts import Generator
from local_da_operating import (OperatingModel, OperatingRules, audit_operating,
                                build_historical_day, support_day)
from run_local_da import archive_result, sha, write_json


def main():
    task = Path(__file__).resolve().parent
    output = task / "capacity_evidence"
    output.mkdir(exist_ok=False)
    base, _, _ = build_historical_day()
    summaries = []
    for basis, folder in [("native_node", "evidence"), ("historical_pf", "historical_pf_evidence")]:
        with np.load(task / folder / "loads.npz", allow_pickle=False) as archive:
            day = replace(base, active_load_mw=archive["active_load_mw"].copy(),
                           reactive_load_mvar=archive["reactive_load_mvar"].copy())
        rules = OperatingRules()
        day, ratings = support_day(day, rules)
        day = replace(day, generators=day.generators + (Generator("EXTERNAL33", 32, np.zeros(96), reactive_limit_mvar=5.),))
        model = OperatingModel(day, rules, ratings, exact=True, seconds=120,
                                log_path=output / f"{basis}.log")
        cap = model.model.addVar(lb=0, ub=5., name="diagnostic_q_capacity_mvar")
        for t in range(96):
            model.generator_q["EXTERNAL33"][t].LB = 0.
            model.model.addConstr(model.generator_q["EXTERNAL33"][t] <= cap,
                                   name=f"diagnostic_q_capacity_{t}")
        model.model.Params.MIPGapAbs = 1e-8
        model.model.setObjective(cap, GRB.MINIMIZE)
        first = model.solve()
        record = {"q_basis": basis, "diagnostic_bus_one_based": 33, "diagnostic_only": True,
                  "capacity_status": first["solver_status_name"], "capacity_stage": first}
        if first["optimal"]:
            record["minimum_capacity_mvar"] = float(cap.X)
            record["capacity_bound_mvar"] = float(model.model.ObjBound)
            cap.UB = float(cap.X) + 1e-6
            model.model.Params.MIPGapAbs = .001
            model.model.setObjective(model.market_objective, GRB.MINIMIZE)
            result = model.solve()
            record["dispatch"] = result
            if result["optimal"]:
                record["audit"] = audit_operating(day, rules, ratings, result)
                record["additional_q_peak_mvar"] = float(result["generator_q"]["EXTERNAL33"].max())
                record["additional_q_integral_mvarh"] = float(result["generator_q"]["EXTERNAL33"].sum() * .25)
                t = int(np.argmin(result["voltage_sq"].min(axis=1)))
                net = networks.case33bw()
                net.load.drop(net.load.index, inplace=True)
                for b in range(1, 33):
                    pp.create_load(net, b, p_mw=float(day.active_load_mw[t, b]), q_mvar=float(day.reactive_load_mvar[t, b]))
                for unit in day.storage:
                    pp.create_sgen(net, unit.bus, p_mw=float(result["discharge"][unit.name][t] - result["charge"][unit.name][t]), q_mvar=0.)
                for gen in day.generators:
                    pp.create_sgen(net, gen.bus, p_mw=float(result["generation"][gen.name][t]),
                                   q_mvar=float(result["generator_q"][gen.name][t]))
                pp.runpp(net, numba=False, tolerance_mva=1e-10, max_iteration=100)
                record["pandapower_worst_period"] = t
                record["pandapower_voltage_difference_max_pu"] = float(abs(net.res_bus.vm_pu.to_numpy() - np.sqrt(result["voltage_sq"][t])).max())
                record["pandapower_pcc_difference_mw"] = float(abs(net.res_ext_grid.p_mw.sum() - result["pcc_mw"][t]))
        model.close()
        archive_result(output / basis, record)
        summary = {key: record[key] for key in ["q_basis", "capacity_status", "minimum_capacity_mvar", "capacity_bound_mvar",
                    "additional_q_peak_mvar", "additional_q_integral_mvarh", "audit", "pandapower_voltage_difference_max_pu",
                    "pandapower_pcc_difference_mw"] if key in record}
        summaries.append(summary)
        write_json(output / "summary.json", {"cases": summaries, "diagnostic_only": True, "main_scenario_resources_changed": False})
        print(json.dumps(summary), flush=True)
    inputs = [Path(__file__), task / "CAPACITY_SPEC.md", ROOT / "src/local_da_operating.py",
              task / "evidence/loads.npz", task / "historical_pf_evidence/loads.npz"]
    write_json(output / "manifest.json", {"inputs": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
               "outputs": {p.name: sha(p) for p in output.iterdir() if p.is_file()}, "diagnostic_only": True})


if __name__ == "__main__":
    main()
