"""Locate withdrawal conflicts without changing the accepted candidate."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandapower as pp
import pandapower.networks as networks
from gurobipy import GRB

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from local_da_candidate import build_candidate_day, stress_cases, candidate_model
from local_da_operating import audit_operating
from run_local_da import archive_result, sha, write_json

TASK = Path(__file__).resolve().parent
PREVIOUS = ROOT / "reports/candidate_q050_2026-11-13"
OUT = TASK / "evidence"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clock(t):
    return f"{t//4:02d}:{15*(t%4):02d}"


def frozen():
    manifest = read(PREVIOUS / "delivery_manifest.json")
    for name, expected in manifest["files"].items():
        assert sha(ROOT / name) == expected, name
    return len(manifest["files"])


def arrays(path, prefix="result/dispatch/"):
    with np.load(path, allow_pickle=False) as data:
        return {k[len(prefix):]: data[k].copy() for k in data.files if k.startswith(prefix)}


def snapshot(day, t):
    return replace(day, active_load_mw=day.active_load_mw[t:t+1].copy(),
                   reactive_load_mvar=day.reactive_load_mvar[t:t+1].copy(),
                   external_price_cny_mwh=day.external_price_cny_mwh[t:t+1].copy(),
                   generators=tuple(replace(g, available_mw=g.available_mw[t:t+1].copy()) for g in day.generators),
                   bids={n: replace(b, **{k: getattr(b,k)[t:t+1].copy() for k in b.__dataclass_fields__})
                         for n,b in day.bids.items()}, terminal_soc_equal=False)


def summary_existing(label, day):
    data = arrays(PREVIOUS / "evidence" / label / "emergency.npz")
    shed, voltage = data["shed_mw"], np.sqrt(data["voltage_sq"])
    times = np.flatnonzero(shed.sum(axis=1) > 1e-6)
    t = int(shed.sum(axis=1).argmax())
    by_bus = shed.sum(axis=0) * .25
    return {"case": label, "shed_periods": [{"period": int(i), "time": clock(int(i)),
            "shed_mw": float(shed[i].sum())} for i in times],
            "shed_by_bus_kwh": {str(int(b+1)): float(by_bus[b]*1000) for b in np.flatnonzero(by_bus > 1e-8)},
            "worst_period": t, "worst_time": clock(t), "worst_shed_mw": float(shed[t].sum()),
            "lower_bound_buses_at_worst": [int(b+1) for b in np.flatnonzero(voltage[t] <= .93+1e-6)],
            "pcc_at_worst_mw": float(data["pcc_mw"][t]),
            "pcc_peak_mw": float(data["pcc_mw"].max()),
            "qcc_at_worst_mvar": float(data["qcc_mvar"][t]),
            "q_external_at_worst_mvar": float(data["generator_q/EXTERNAL33"][t]),
            "generator_q_at_worst_mvar": {g.name: float(data[f"generator_q/{g.name}"][t]) for g in day.generators}}


def iis(model, folder, t):
    m = model.model
    for c in m.getConstrs():
        if c.ConstrName.startswith("R"):
            row = m.getRow(c)
            names = [row.getVar(i).VarName for i in range(row.size())]
            if any(n.startswith("voltage_sq") for n in names):
                c.ConstrName = "voltage_relation_" + c.ConstrName
            elif any(n.startswith("energy_") for n in names):
                c.ConstrName = "soc_relation_" + c.ConstrName
    m.update()
    m.Params.TimeLimit = 15
    m.computeIIS()
    record = {"original_period": t, "time": clock(t), "iis_minimal": bool(m.IISMinimal),
              "linear_constraints": [c.ConstrName for c in m.getConstrs() if c.IISConstr],
              "quadratic_constraints": [c.QCName for c in m.getQConstrs() if c.IISQConstr],
              "bounds": [{"variable": v.VarName, "lower": float(v.LB) if v.IISLB else None,
                          "upper": float(v.UB) if v.IISUB else None}
                         for v in m.getVars() if v.IISLB or v.IISUB]}
    write_json(folder / "iis.json", record)
    m.write(str(folder / "conflict.ilp"))
    return {"iis_minimal": record["iis_minimal"],
            "linear_count": len(record["linear_constraints"]),
            "quadratic_count": len(record["quadratic_constraints"]),
            "voltage_lower_buses_one_based": sorted({int(b["variable"].split(",")[1][:-1])+1
                  for b in record["bounds"] if b["variable"].startswith("voltage_sq[") and b["lower"] is not None})}


def pp_check(day, result):
    t, bus = np.unravel_index(np.argmin(result["voltage_sq"]), result["voltage_sq"].shape)
    p, q = day.active_load_mw[t].copy(), day.reactive_load_mvar[t].copy()
    for unit in day.storage:
        p[unit.bus] += result["charge"][unit.name][t] - result["discharge"][unit.name][t]
    for gen in day.generators:
        p[gen.bus] -= result["generation"][gen.name][t]
        q[gen.bus] -= result["generator_q"][gen.name][t]
    net = networks.case33bw()
    net.load.drop(net.load.index, inplace=True)
    for b in range(1, 33):
        pp.create_load(net, b, p_mw=float(p[b]), q_mvar=float(q[b]))
    pp.runpp(net, numba=False, tolerance_mva=1e-10, max_iteration=100)
    error = float(abs(net.res_bus.vm_pu.to_numpy()-np.sqrt(result["voltage_sq"][t])).max())
    pe = float(abs(net.res_ext_grid.p_mw.sum()-result["pcc_mw"][t]))
    return {"period": int(t), "time": clock(int(t)), "weak_bus_one_based": int(bus+1),
            "voltage_min_pu": float(net.res_bus.vm_pu.min()), "voltage_difference_max_pu": error,
            "pcc_difference_mw": pe, "passed": bool(net.converged and max(error,pe) <= 1e-5)}


def relaxation(day, rules, ratings, folder, *, export=False, t=None):
    folder.mkdir()
    selected = replace(day, export_limit_mw=None) if export else snapshot(day, t)
    model = candidate_model(selected, rules, ratings, exact=False, log_path=folder/"solver.log")
    try:
        result = model.solve()
        archive_result(folder/"dispatch", result)
        report = {"status": result["solver_status_name"], "optimal": result["optimal"],
                  "mutual_exclusion_relaxed": True}
        if t is not None and result["solver_status"] == GRB.INFEASIBLE:
            report["conflict"] = iis(model, folder, t)
    finally:
        model.close()
    write_json(folder/"summary.json", report)
    return report


def probe(day, rules, ratings, folder, mode):
    folder.mkdir()
    model = candidate_model(day, rules, ratings, log_path=folder/"solver.log")
    m = model.model
    if mode == "voltage_lower":
        slack = m.addVar(lb=0, ub=.93**2-.5**2, name="voltage_square_relaxation")
        for (t,b), v in model.v.items():
            v.LB = .5**2
            m.addConstr(v >= .93**2 - slack, name=f"soft_voltage_{t}_{b}")
        tolerance = 1e-8
    else:
        slack = m.addVar(lb=0, ub=3., name="extra_capacitive_capacity_mvar")
        for t in range(day.periods):
            model.generator_q["EXTERNAL33"][t].UB = 3.5
            m.addConstr(model.generator_q["EXTERNAL33"][t] <= .5+slack,
                        name=f"extra_q_limit_{t}")
        tolerance = 1e-7
    record = {"mode": mode, "diagnostic_only": True, "qualified_for_settlement": False}
    try:
        m.Params.MIPGapAbs = 1e-8
        m.Params.MIPGap = 1e-8
        m.setObjective(slack, GRB.MINIMIZE)
        first = model.solve()
        record["minimum_stage"] = first
        if first["optimal"]:
            optimum = float(slack.X)
            record["primary_optimum"] = optimum
            m.addConstr(slack <= optimum+tolerance, name="primary_optimum_cap")
            m.setObjective(model.market_objective, GRB.MINIMIZE)
            m.Params.MIPGapAbs = .001
            result = model.solve()
            record["dispatch"] = result
            if result["optimal"]:
                if mode == "voltage_lower":
                    lower = float(np.sqrt(.93**2 - slack.X))
                    check_day = replace(day, network=replace(day.network, voltage_min=lower))
                    record["minimum_lower_bound_pu"] = float(np.sqrt(.93**2-optimum))
                    record["used_lower_bound_pu"] = lower
                    record["voltage_relaxation_pu"] = .93-record["minimum_lower_bound_pu"]
                else:
                    capacity = .5+float(slack.X)
                    check_day = replace(day, generators=tuple(replace(g, reactive_limit_mvar=capacity)
                                 if g.name=="EXTERNAL33" else g for g in day.generators))
                    record["minimum_total_q_capacity_mvar"] = .5+optimum
                    record["used_q_capacity_mvar"] = capacity
                record["audit"] = audit_operating(check_day, rules, ratings, result)
                record["pandapower"] = pp_check(check_day, result)
                record["ac_validated_recovery"] = bool(record["audit"]["passed"] and record["pandapower"]["passed"])
                voltage = np.sqrt(result["voltage_sq"])
                record["voltage_min_pu"] = float(voltage.min())
                record["pcc_peak_mw"] = float(result["pcc_mw"].max())
                record["external_q_peak_mvar"] = float(result["generator_q"]["EXTERNAL33"].max())
                record["weak_points"] = [{"period": int(t), "time": clock(int(t)), "bus_one_based": int(b+1),
                                          "voltage_pu": float(voltage[t,b])}
                                         for t,b in zip(*np.where(voltage <= voltage.min()+1e-6))]
        archive_result(folder/"result", record)
    finally:
        model.close()
    compact = {k:v for k,v in record.items() if k not in {"dispatch", "minimum_stage"}}
    compact["minimum_status"] = record["minimum_stage"]["solver_status_name"]
    compact["dispatch_status"] = record.get("dispatch",{}).get("solver_status_name")
    write_json(folder/"summary.json", compact)
    return compact


def main():
    preserved = frozen()
    OUT.mkdir(exist_ok=False)
    day, rules, ratings, context, _ = build_candidate_day()
    assert day.import_limit_mw is None and day.network.current_sq_limit is None
    result = {"candidate_files_preserved": preserved, "context": context, "cases": [],
              "import_limit_mw": None, "qcc_limits": None, "thermal_limits": None,
              "export_limit_mw": day.export_limit_mw, "qualified_for_settlement": False}
    for label, case in stress_cases(day):
        if not (label.startswith("zero_") or label=="all_zero_quantity"):
            continue
        folder = OUT/label
        folder.mkdir()
        record = summary_existing(label, case)
        archive_result(folder/"inputs", {"day_p": case.active_load_mw, "day_q": case.reactive_load_mvar,
                      "bids": {name: {k:getattr(b,k) for k in b.__dataclass_fields__} for name,b in case.bids.items()}})
        record["snapshot_relaxation"] = relaxation(case, rules, ratings, folder/"snapshot", t=record["worst_period"])
        record["unlimited_exchange_relaxation"] = relaxation(case, rules, ratings, folder/"unlimited_exchange", export=True)
        for mode in ["voltage_lower", "extra_q33"]:
            record[mode] = probe(case, rules, ratings, folder/mode, mode)
            print(json.dumps({"case": label, "mode": mode,
                              "result": {k:record[mode].get(k) for k in ["minimum_status", "dispatch_status", "primary_optimum", "ac_validated_recovery"]}}), flush=True)
        result["cases"].append(record)
        write_json(OUT/"summary.json", result)
    assert frozen() == preserved
    inputs = [Path(__file__), TASK/"SPEC.md", PREVIOUS/"delivery_manifest.json"]
    inputs += [ROOT/"src"/name for name in ["local_da_contracts.py", "local_da_clearing.py", "local_da_operating.py", "local_da_candidate.py", "local_da_accounting.py"]]
    write_json(OUT/"manifest.json", {"inputs": {str(p.relative_to(ROOT)):sha(p) for p in inputs},
              "outputs": {str(p.relative_to(OUT)):sha(p) for p in OUT.rglob("*") if p.is_file()}})


if __name__ == "__main__":
    main()
