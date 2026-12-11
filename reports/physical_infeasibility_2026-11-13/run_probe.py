"""Diagnose frozen IEEE33 infeasibility without changing the market scenario."""

from dataclasses import replace
import csv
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
from run_local_da import build_day, sha, write_json, archive_result
from local_da_clearing import ClearingModel

TASK = Path(__file__).resolve().parent
OUT = TASK / "evidence"


def slice_day(day, indices):
    indices = np.asarray(indices)
    return replace(day, active_load_mw=day.active_load_mw[indices].copy(),
                   reactive_load_mvar=day.reactive_load_mvar[indices].copy(),
                   external_price_cny_mwh=day.external_price_cny_mwh[indices].copy(),
                   generators=tuple(replace(g, available_mw=g.available_mw[indices].copy())
                                    for g in day.generators),
                   bids={name: replace(bid, **{key: getattr(bid, key)[indices].copy()
                         for key in bid.__dataclass_fields__}) for name, bid in day.bids.items()})


def ac_sweep(day, result, load_p=None, load_q=None, extra_q=None):
    """Independent AC injection replay with voltage limits deliberately unenforced."""
    p = day.active_load_mw.copy() if load_p is None else load_p.copy()
    q = day.reactive_load_mvar.copy() if load_q is None else load_q.copy()
    for unit in day.storage:
        p[:, unit.bus] += result["charge"][unit.name] - result["discharge"][unit.name]
    for gen in day.generators:
        p[:, gen.bus] -= result["generation"][gen.name]
        q[:, gen.bus] -= result["generator_q"][gen.name]
    if extra_q is not None:
        q -= extra_q
    power = p + 1j * q
    net = day.network
    voltage = np.ones(power.shape, complex)
    iterations = 0
    for iterations in range(1000):
        currents = np.conj(power / voltage)
        branches = np.zeros((day.periods, len(net.branches)), complex)
        for line in reversed(range(len(net.branches))):
            start, end = net.branches[line]
            branches[:, line] = currents[:, end]
            currents[:, start] += branches[:, line]
        updated = np.ones(power.shape, complex)
        for line, (start, end) in enumerate(net.branches):
            updated[:, end] = updated[:, start] - complex(net.r_mw_base[line], net.x_mw_base[line]) * branches[:, line]
        delta = abs(updated - voltage).max()
        voltage = updated
        if delta < 1e-11:
            break
    return abs(voltage), currents[:, net.slack], bool(delta < 1e-11), iterations + 1


def pp_replay(day, result, load_p, load_q, extra_q, t=0):
    net = networks.case33bw()
    net.load.drop(net.load.index, inplace=True)
    for b in range(1, 33):
        pp.create_load(net, b, p_mw=float(load_p[t, b]), q_mvar=float(load_q[t, b]))
    for unit in day.storage:
        pp.create_sgen(net, unit.bus, p_mw=float(result["discharge"][unit.name][t]
                      - result["charge"][unit.name][t]), q_mvar=0)
    for gen in day.generators:
        pp.create_sgen(net, gen.bus, p_mw=float(result["generation"][gen.name][t]),
                       q_mvar=float(result["generator_q"][gen.name][t]))
    for b in range(1, 33):
        if abs(extra_q[t, b]) > 0:
            pp.create_sgen(net, b, p_mw=0, q_mvar=float(extra_q[t, b]))
    pp.runpp(net, algorithm="nr", tolerance_mva=1e-10, max_iteration=100,
             calculate_voltage_angles=True, numba=False)
    return {"converged": bool(net.converged), "voltage_pu": net.res_bus.vm_pu.to_numpy().tolist(),
            "pcc_mw": float(net.res_ext_grid.p_mw.sum()),
            "qcc_mvar": float(net.res_ext_grid.q_mvar.sum())}


def annotate_constraints(model):
    for c in model.model.getConstrs():
        if not c.ConstrName.startswith("R"):
            continue
        row = model.model.getRow(c)
        names = [row.getVar(i).VarName for i in range(row.size())]
        if any(name.startswith("voltage_sq") for name in names):
            c.ConstrName = "voltage_relation_" + c.ConstrName
        elif any(name.startswith("energy_") for name in names):
            c.ConstrName = "soc_relation_" + c.ConstrName
    model.model.update()


def capture_iis(model, label, indices):
    m = model.model
    m.computeIIS()
    m.write(str(OUT / f"{label}_iis.ilp"))
    rows = []
    for c in m.getConstrs():
        if c.IISConstr:
            row = m.getRow(c)
            rows.append({"name": c.ConstrName, "sense": c.Sense, "rhs": float(c.RHS),
                         "terms": [{"variable": row.getVar(i).VarName,
                                    "coefficient": float(row.getCoeff(i))} for i in range(row.size())]})
    record = {"original_periods": list(indices), "iis_minimal": bool(m.IISMinimal),
              "linear_constraints": rows,
              "quadratic_constraints": [c.QCName for c in m.getQConstrs() if c.IISQConstr],
              "bounds": [{"variable": v.VarName, "lower": float(v.LB) if v.IISLB else None,
                          "upper": float(v.UB) if v.IISUB else None}
                         for v in m.getVars() if v.IISLB or v.IISUB]}
    write_json(OUT / f"{label}_iis.json", record)
    return {"iis_minimal": record["iis_minimal"], "linear_count": len(rows),
            "quadratic_count": len(record["quadratic_constraints"]), "bound_count": len(record["bounds"])}


def probe(day, label, mode="baseline", *, fixed_generation=True, iis=False,
          indices=None, single_q_bus=None):
    """Each relaxation has its own objective and is never used for settlement."""
    cm = ClearingModel(day, exact=False, seconds=90)
    m = cm.model
    annotate_constraints(cm)
    primary = gp.LinExpr()
    adjustments = {}
    if fixed_generation and mode != "curtail":
        for gen in day.generators:
            for t in range(day.periods):
                cm.generation[gen.name][t].LB = float(gen.available_mw[t])
    if mode == "voltage":
        slack = m.addVar(lb=0, ub=.93**2 - .5**2, name="common_voltage_square_slack")
        for t in range(day.periods):
            for b in range(1, 33):
                cm.v[t, b].LB = .5**2
                m.addConstr(cm.v[t, b] + slack >= .93**2,
                            name=f"soft_voltage_{t}_{b}")
        primary += slack
        adjustments["voltage_square_slack"] = slack
    elif mode in {"q_extra", "q_capability", "q_load", "p_load", "p_load_pf"}:
        if mode in {"q_extra", "q_capability"}:
            buses = [single_q_bus] if single_q_bus is not None else [g.bus for g in day.generators]
        else:
            buses = list(range(1, 33))
        values = {}
        for t in range(day.periods):
            for b in buses:
                upper = GRB.INFINITY
                if mode == "q_capability":
                    gen = next(g for g in day.generators if g.bus == b)
                    rating = .3 if gen.name.startswith("PV") else 1.
                    upper = float(np.sqrt(max(0., rating**2 - gen.available_mw[t]**2)))
                elif mode == "q_load":
                    upper = float(day.reactive_load_mvar[t, b])
                elif mode in {"p_load", "p_load_pf"}:
                    upper = float(day.active_load_mw[t, b])
                var = m.addVar(lb=0, ub=upper, name=f"adjustment_{t}_{b}")
                values[t, b] = var
                primary += day.dt_hours * var
                constraint = cm.balance[t, b] if mode.startswith("p_load") else m.getConstrByName(f"reactive_balance_{t}_{b}")
                m.chgCoeff(constraint, var, 1.)
                if mode == "p_load_pf":
                    ratio = day.reactive_load_mvar[t, b] / day.active_load_mw[t, b] if day.active_load_mw[t, b] > 0 else 0.
                    m.chgCoeff(m.getConstrByName(f"reactive_balance_{t}_{b}"), var, float(ratio))
        adjustments["values"] = values
    elif mode == "curtail":
        for gen in day.generators:
            primary += day.dt_hours * gp.quicksum(float(gen.available_mw[t]) - cm.generation[gen.name][t]
                                                 for t in range(day.periods))
    losses = gp.quicksum(float(day.network.r_mw_base[l]) * cm.i[t, l]
                        for t in range(day.periods) for l in range(32))
    throughput = gp.quicksum(cm.charge[u.name][t] + cm.discharge[u.name][t]
                            for t in range(day.periods) for u in day.storage)
    secondary = losses + 1e-4 * throughput
    if mode == "baseline":
        primary = secondary
    m.setObjective(primary, GRB.MINIMIZE)
    first = cm.solve()
    record = {"label": label, "mode": mode, "original_periods": list(indices or range(day.periods)),
              "fixed_generation": fixed_generation, "first_status": first["solver_status"],
              "initial_soc": .5, "terminal_soc_equal": day.terminal_soc_equal,
              "storage_complementarity": "relaxed; overlap explicitly audited"}
    if not first["optimal"]:
        if iis and first["solver_status"] == 3:
            record["iis"] = capture_iis(cm, label, record["original_periods"])
        cm.close()
        write_json(OUT / f"{label}.json", record)
        print(json.dumps({"label": label, "status": record["first_status"]}), flush=True)
        return record
    optimum = float(m.ObjVal)
    record["primary_optimum"] = optimum
    if mode != "baseline":
        m.addConstr(primary <= optimum + max(1e-8, abs(optimum) * 1e-7), name="primary_optimum_cap")
        m.setObjective(secondary, GRB.MINIMIZE)
        result = cm.solve()
    else:
        result = first
    record["secondary_status"] = result["solver_status"]
    if not result["optimal"]:
        cm.close()
        write_json(OUT / f"{label}.json", record)
        return record
    p, q = day.active_load_mw.copy(), day.reactive_load_mvar.copy()
    extra = np.zeros_like(q)
    changes = np.zeros_like(p)
    if "values" in adjustments:
        for (t, b), var in adjustments["values"].items():
            changes[t, b] = var.X
        if mode in {"q_extra", "q_capability"}:
            extra = changes.copy()
        elif mode == "q_load":
            q -= changes
        else:
            p -= changes
            if mode == "p_load_pf":
                q -= np.divide(day.reactive_load_mvar, day.active_load_mw,
                               out=np.zeros_like(q), where=day.active_load_mw > 0) * changes
    if mode == "voltage":
        record["minimum_common_voltage_relaxation_pu"] = .93 - np.sqrt(.93**2 - optimum)
        record["achieved_voltage_lower_pu"] = float(np.sqrt(.93**2 - adjustments["voltage_square_slack"].X))
    v, pcc, converged, iterations = ac_sweep(day, result, p, q, extra)
    gap = result["voltage_sq"][:, [a for a, _ in day.network.branches]] * result["current_sq"] - result["branch_p"]**2 - result["branch_q"]**2
    overlap = max(float(np.minimum(result["charge"][u.name], result["discharge"][u.name]).max()) for u in day.storage)
    record.update(ac_converged=converged, ac_iterations=iterations, ac_voltage_min_pu=float(v.min()),
                  ac_voltage_max_pu=float(v.max()), ac_voltage_difference_max_pu=float(abs(v - np.sqrt(result["voltage_sq"])).max()),
                  ac_pcc_difference_max_mw=float(abs(pcc.real - result["pcc_mw"]).max()),
                  cone_gap_max_mw2=float(abs(gap).max()), storage_overlap_max_mw=overlap,
                  adjustment_peak_total=float(changes.sum(axis=1).max()),
                  adjustment_integral=float(changes.sum() * day.dt_hours),
                  adjustment_bus_integrals={str(b + 1): float(changes[:, b].sum() * day.dt_hours)
                                            for b in range(1, 33) if changes[:, b].max() > 1e-7},
                  model_voltage_min_pu=float(np.sqrt(result["voltage_sq"]).min()))
    record["ac_validated_recovery"] = bool(converged and record["ac_voltage_difference_max_pu"] < 1e-5
        and record["ac_pcc_difference_max_mw"] < 1e-5 and overlap < 1e-6
        and v.min() >= (.93 if mode != "voltage" else record["achieved_voltage_lower_pu"]) - 1e-6
        and v.max() <= 1.05 + 1e-6)
    if day.periods <= 3 or label == "day_voltage":
        t = int(np.argmin(v.min(axis=1)))
        check = pp_replay(day, result, p, q, extra, t)
        check["period_local"] = t
        check["sweep_voltage_difference_max_pu"] = float(abs(np.asarray(check["voltage_pu"]) - v[t]).max())
        check["sweep_pcc_difference_mw"] = float(abs(check["pcc_mw"] - pcc.real[t]))
        record["pandapower"] = check
    archive_result(OUT / f"{label}_arrays", {"dispatch": result, "load_p": p, "load_q": q,
                                            "extra_q": extra, "adjustment": changes, "ac_voltage": v})
    cm.close()
    write_json(OUT / f"{label}.json", record)
    print(json.dumps({k: record[k] for k in ["label", "first_status", "primary_optimum", "ac_voltage_min_pu", "ac_validated_recovery"]}), flush=True)
    return record


def load_summary(day):
    p, q = day.active_load_mw, day.reactive_load_mvar
    totals = p.sum(axis=1)
    rows = []
    mapping = list(csv.DictReader((ROOT / "reports/multi_user_load_2026-11-13/evidence/source_bus_mapping.csv").open(encoding="utf-8-sig")))
    for row in mapping:
        b = int(row["bus_zero_based"])
        rows.append(dict(row, p_1145_mw=float(p[47, b]), q_1145_mvar=float(q[47, b]),
                         daily_peak_mw=float(p[:, b].max()), energy_mwh=float(p[:, b].sum() * .25)))
    native = networks.case33bw()
    native_p = np.zeros(33)
    native_q = np.zeros(33)
    for _, row in native.load.iterrows():
        native_p[int(row.bus)] += row.p_mw
        native_q[int(row.bus)] += row.q_mvar
    pp.runpp(native, numba=False, tolerance_mva=1e-10)
    summary = {"source_count": len(rows), "active_bus_count": int((p.max(axis=0) > 0).sum()),
               "mapping_rule": "Source-ID order, not geography or original IEEE33 nodal demand shares",
               "peak_mw": float(totals.max()), "peak_period": int(totals.argmax()),
               "minimum_mw": float(totals.min()), "mean_mw": float(totals.mean()),
               "energy_mwh": float(totals.sum() * .25), "q_peak_mvar": float(q.sum(axis=1).max()),
               "q_at_p_peak_mvar": float(q[totals.argmax()].sum()),
               "native_p_mw": float(native_p.sum()), "native_q_mvar": float(native_q.sum()),
               "native_voltage_min_pu": float(native.res_bus.vm_pu.min()),
               "p_1145_mw": float(p[47].sum()), "q_1145_mvar": float(q[47].sum()),
               "renewables_1145": {g.name: float(g.available_mw[47]) for g in day.generators},
               "bus_rows": rows, "native_p_by_bus": native_p.tolist(), "native_q_by_bus": native_q.tolist()}
    write_json(OUT / "load_summary.json", summary)
    return summary


def sensitivity(day, label):
    """Finite differences hold every other injection fixed, with no redispatch."""
    with np.load(OUT / f"{label}_arrays.npz", allow_pickle=False) as archive:
        def retrieve(prefix):
            return {key[len(prefix):]: archive[key].copy() for key in archive.files if key.startswith(prefix)}
        result = {"charge": retrieve("result/dispatch/charge/"),
                  "discharge": retrieve("result/dispatch/discharge/"),
                  "generation": retrieve("result/dispatch/generation/"),
                  "generator_q": retrieve("result/dispatch/generator_q/")}
        p, q, extra = [archive[f"result/{key}"].copy() for key in ["load_p", "load_q", "extra_q"]]
    base, _, ok, _ = ac_sweep(day, result, p, q, extra)
    target = int(base[0].argmin())
    records = []
    for b in range(1, 33):
        item = {"injection_bus_one_based": b + 1, "target_bus_one_based": target + 1}
        for kind in ["p", "q"]:
            derivatives = []
            for epsilon in [.001, .0001]:
                a, c = p.copy(), q.copy()
                (a if kind == "p" else c)[0, b] -= epsilon
                right, _, kr, _ = ac_sweep(day, result, a, c, extra)
                (a if kind == "p" else c)[0, b] += 2 * epsilon
                left, _, kl, _ = ac_sweep(day, result, a, c, extra)
                derivatives.append(float((right[0, target] - left[0, target]) / (2 * epsilon)))
                ok = ok and kr and kl
            item[f"dv_d{kind}_pu_per_mw_or_mvar"] = derivatives[-1]
            item[f"{kind}_two_scale_difference"] = abs(derivatives[0] - derivatives[1])
        records.append(item)
    report = {"operating_point": label, "ac_converged_all": ok, "target_bus_one_based": target + 1,
              "base_min_voltage_pu": float(base.min()), "buses_below_093": [int(b + 1) for b in np.flatnonzero(base[0] < .93 - 1e-6)],
              "q_ranking": sorted(records, key=lambda r: -r["dv_dq_pu_per_mw_or_mvar"]),
              "p_ranking": sorted(records, key=lambda r: -r["dv_dp_pu_per_mw_or_mvar"])}
    write_json(OUT / f"sensitivity_{label}.json", report)


def main():
    OUT.mkdir(exist_ok=False)
    day, context = build_day("2022-12-22")
    prior_paths = [ROOT / "reports" / name / "delivery_manifest.json" for name in
                   ["load_selection_2026-11-13", "multi_user_load_2026-11-13", "local_da_clearing_2026-11-13"]]
    before = {str(p.relative_to(ROOT)): sha(p) for p in prior_paths}
    write_json(OUT / "context.json", context)
    summary = load_summary(day)
    cases = []
    for t in [46, 47, 48]:
        cases.append(probe(slice_day(day, [t]), f"period{t}_curtailable", fixed_generation=False, iis=True, indices=[t]))
    cases.append(probe(slice_day(day, [46, 47, 48]), "window46_48", fixed_generation=False, iis=True, indices=[46, 47, 48]))
    local = slice_day(day, [47])
    cases.append(probe(local, "period47_fixed", iis=True, indices=[47]))
    for mode in ["voltage", "q_extra", "q_capability", "q_load", "p_load", "p_load_pf", "curtail"]:
        cases.append(probe(local, f"period47_{mode}", mode, indices=[47]))
    for bus in [21, 23, 30]:
        cases.append(probe(local, f"period47_q_bus{bus+1}", "q_extra", indices=[47], single_q_bus=bus))
    for mode in ["voltage", "q_extra", "q_capability", "q_load", "p_load", "p_load_pf", "curtail"]:
        cases.append(probe(day, f"day_{mode}", mode))
    sensitivity(local, "period47_voltage")
    sensitivity(local, "period47_q_extra")
    # Replace spatial shares only in a diagnostic comparator, preserving totals.
    native_p = np.asarray(summary["native_p_by_bus"])
    native_q = np.asarray(summary["native_q_by_bus"])
    redistributed = replace(local, active_load_mw=local.active_load_mw.sum(axis=1)[:, None] * (native_p / native_p.sum())[None, :],
                            reactive_load_mvar=local.reactive_load_mvar.sum(axis=1)[:, None] * (native_q / native_q.sum())[None, :])
    cases.append(probe(redistributed, "period47_native_spatial_shares", indices=[47]))
    zero_q = replace(local, reactive_load_mvar=np.zeros_like(local.reactive_load_mvar))
    cases.append(probe(zero_q, "period47_zero_load_q", indices=[47]))
    write_json(OUT / "summary.json", {"cases": cases, "prior_manifests_before": before,
                                      "prior_manifests_unchanged": before == {str(p.relative_to(ROOT)): sha(p) for p in prior_paths},
                                      "thermal_limit_probe": "NOT_APPLICABLE_NO_THERMAL_LIMITS_IN_MODEL",
                                      "main_scenario_changed": False, "prices_or_settlement_computed": False})
    inputs = [Path(__file__), TASK / "SPEC.md", ROOT / "src/local_da_clearing.py", ROOT / "src/run_local_da.py",
              ROOT / "src/local_da_contracts.py", ROOT / "reports/multi_user_load_2026-11-13/evidence/bus_active_load_mw.npz",
              ROOT / "reports/multi_user_load_2026-11-13/evidence/source_bus_mapping.csv"] + prior_paths
    write_json(OUT / "manifest.json", {"inputs": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
                                       "outputs": {p.name: sha(p) for p in OUT.iterdir() if p.is_file()},
                                       "diagnostic_only": True})


if __name__ == "__main__":
    main()
