"""Run the authorized historical-map candidate and active-bid stress cases."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as networks

from local_da_accounting import settle_day
from local_da_candidate import build_candidate_day, price_candidate, solve_candidate, stress_cases
from run_local_da import ROOT, archive_result, sha, write_json


def pp_worst(day, result):
    t = int(np.argmin(result["voltage_sq"].min(axis=1)))
    net = networks.case33bw()
    net.load.drop(net.load.index, inplace=True)
    for b in range(1, 33):
        pp.create_load(net, b, p_mw=float(day.active_load_mw[t, b] - result["shed_mw"][t, b]),
                       q_mvar=float(day.reactive_load_mvar[t, b] - result["shed_q_mvar"][t, b]))
    for unit in day.storage:
        pp.create_sgen(net, unit.bus, p_mw=float(result["discharge"][unit.name][t] - result["charge"][unit.name][t]), q_mvar=0)
    for gen in day.generators:
        pp.create_sgen(net, gen.bus, p_mw=float(result["generation"][gen.name][t]),
                       q_mvar=float(result["generator_q"][gen.name][t]))
    pp.runpp(net, numba=False, tolerance_mva=1e-10, max_iteration=100)
    v_error = float(abs(net.res_bus.vm_pu.to_numpy() - np.sqrt(result["voltage_sq"][t])).max())
    p_error = float(abs(net.res_ext_grid.p_mw.sum() - result["pcc_mw"][t]))
    return {"period": t, "converged": bool(net.converged), "voltage_difference_max_pu": v_error,
            "pcc_difference_mw": p_error, "passed": bool(net.converged and v_error < 1e-5 and p_error < 1e-5)}


def save_inputs(path, day):
    arrays = {"active_load_mw": day.active_load_mw, "reactive_load_mvar": day.reactive_load_mvar,
              "external_price_cny_mwh": day.external_price_cny_mwh}
    for name, bid in day.bids.items():
        arrays.update({f"bid/{name}/{key}": getattr(bid, key) for key in bid.__dataclass_fields__})
    arrays.update({f"available/{g.name}": g.available_mw for g in day.generators})
    np.savez_compressed(path, **arrays)


def summarize(label, result):
    dispatch = result.get("dispatch", result.get("minimum_shedding_stage", {}))
    record = {"case": label, "status": dispatch.get("solver_status_name", "UNAVAILABLE"),
              "optimal": dispatch.get("optimal", False), "solution_count": dispatch.get("solution_count", 0),
              "physical_qualified": result.get("physical_qualified", False)}
    if dispatch.get("solution_count"):
        record.update(shed_mwh=dispatch["shed_mwh"], voltage_min_pu=float(np.sqrt(dispatch["voltage_sq"]).min()),
                      voltage_max_pu=float(np.sqrt(dispatch["voltage_sq"]).max()),
                      external_q_peak_mvar=float(dispatch["generator_q"]["EXTERNAL33"].max()),
                      total_storage_discharge_mwh=float(sum(v.sum() for v in dispatch["discharge"].values()) * .25),
                      initial_inventory_change_mwh={name: float(values[-1] - values[0]) for name, values in dispatch["energy"].items()},
                      integer_variables=dispatch["declared_integer_variables"], binary_variables=dispatch["declared_binary_variables"])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=float, default=120.)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT) or not np.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("A new repository output path and positive finite solve budget are required")
    day, rules, ratings, context, mapping = build_candidate_day()
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "context.json", context)
    write_json(output / "mapping.json", mapping)
    write_json(output / "reactive_ratings_mva.json", ratings)
    cases = stress_cases(day)
    summaries, reference = [], None
    for label, case in cases:
        print(f"Starting {label}", flush=True)
        folder = output / label
        folder.mkdir()
        save_inputs(folder / "inputs.npz", case)
        write_json(folder / "case.json", {"label": label, "terminal_soc_equal": case.terminal_soc_equal,
                                           "allow_emergency_shedding": False})
        result = solve_candidate(case, rules, ratings, seconds=args.seconds, log_path=folder / "full_service.log")
        if result.get("dispatch", {}).get("optimal"):
            result["pandapower"] = pp_worst(case, result["dispatch"])
            result["physical_qualified"] = result["physical_qualified"] and result["pandapower"]["passed"]
        archive_result(folder / "full_service", result)
        summary = summarize(label, result)
        if result.get("dispatch", {}).get("solver_status") == 3:
            fallback = solve_candidate(case, replace(rules, allow_emergency_shedding=True), ratings,
                                        seconds=args.seconds, log_path=folder / "emergency.log")
            if fallback.get("dispatch", {}).get("optimal"):
                fallback["pandapower"] = pp_worst(case, fallback["dispatch"])
                fallback["physical_qualified"] = fallback["physical_qualified"] and fallback["pandapower"]["passed"]
            archive_result(folder / "emergency", fallback)
            summary["emergency"] = summarize(label, fallback)
        summaries.append(summary)
        if label == "reference" and summary["physical_qualified"]:
            reference = result["dispatch"]
        write_json(output / "summary.json", {"context": context, "cases": summaries,
                   "pricing": "NOT_TESTED", "training_started": False})
        print(json.dumps(summary), flush=True)
    price_status = {"qualified_for_settlement": False, "price_qualification": "NOT_TESTED"}
    if reference is not None:
        print("Starting reference pricing qualification", flush=True)
        folder = output / "reference"
        priced = price_candidate(day, rules, ratings, reference, seconds=args.seconds, output_folder=folder)
        archive_result(folder / "pricing", priced)
        price_status = {key: priced[key] for key in ["qualified_for_settlement", "price_qualification", "failure",
                        "conditional_objective_difference_cny", "idle_direction_stable", "idle_price_difference_max_cny_mwh"] if key in priced}
        if priced["qualified_for_settlement"]:
            write_json(folder / "settlement.json", settle_day(day, priced,
                       inventory_price_cny_mwh=float(day.external_price_cny_mwh[-1])))
        print(json.dumps(price_status), flush=True)
    write_json(output / "summary.json", {"context": context, "cases": summaries,
               "pricing": price_status, "training_started": False})
    names = ["src/local_da_candidate.py", "src/run_candidate_q050.py", "src/local_da_operating.py",
             "src/local_da_clearing.py", "src/local_da_contracts.py", "src/local_da_accounting.py",
             "src/run_local_da.py", "src/grid.py", "reports/candidate_q050_2026-11-13/SPEC.md",
             "reports/historical_mapping_da_2026-11-13/historical_pf_evidence/manifest.json",
             "reports/historical_mapping_da_2026-11-13/historical_pf_evidence/loads.npz",
             "reports/historical_mapping_da_2026-11-13/delivery_manifest.json",
             "data/processed/industry_meter_bus_map_v2.csv", "data/processed/v2_cy_jn_2025/common_split.json",
             "data/processed/v2_cy_jn_2025/price_curves.npz"]
    write_json(output / "manifest.json", {"inputs": {name: sha(ROOT / name) for name in names},
               "outputs": {str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()},
               "research_candidate_only": True, "formal_training_ready": False})


if __name__ == "__main__":
    main()
