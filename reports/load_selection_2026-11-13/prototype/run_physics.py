"""Diagnose forced-service real loads on the unmodified IEEE33 network."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as networks

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "reports/load_selection_2026-11-13"
DATA = TASK / "evidence/selection_extended"
OUTPUT = TASK / "evidence/physics"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=True,
                                    sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def power_flow(net):
    pp.runpp(net, algorithm="nr", init="flat", numba=False,
             tolerance_mva=1e-10, max_iteration=50, calculate_voltage_angles=True)
    assert net.converged
    active = float(net.res_ext_grid.p_mw.sum() - net.res_load.p_mw.sum()
                   - net.res_line.pl_mw.sum())
    reactive = float(net.res_ext_grid.q_mvar.sum() - net.res_load.q_mvar.sum()
                     - net.res_line.ql_mvar.sum())
    if abs(active) > 1e-7 or abs(reactive) > 1e-7:
        raise ValueError(f"AC balance residual exceeded tolerance: {active}, {reactive}")
    return active, reactive


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    verification = json.loads((TASK / "evidence/verification_final.json").read_text())
    assert verification["verdict"] == "PASS_DATA_ONLY"
    assert verification["selection_manifest_sha256"] == sha(DATA / "manifest.json")
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, expected in manifest["outputs"].items():
        assert sha(DATA / name) == expected
    net = networks.case33bw()
    assert list(net.bus.index) == list(range(33))
    assert np.isclose(net.load.p_mw.sum(), 3.715)
    assert np.isclose(net.load.q_mvar.sum(), 2.3)
    assert len(net.ext_grid) == 1 and net.ext_grid.vm_pu.iloc[0] == 1.
    assert len(net.sgen) == len(net.gen) == len(net.storage) == len(net.shunt) == 0
    pp.to_json(net, str(OUTPUT / "case33bw_original.json"))
    net.line.to_csv(OUTPUT / "original_lines.csv", index_label="line_id")
    net.load.to_csv(OUTPUT / "original_loads.csv", index_label="load_id")
    net.bus.to_csv(OUTPUT / "original_buses.csv", index_label="bus_id")
    load_ids = {}
    ratios = np.zeros(33)
    for bus in range(1, 33):
        ids = net.load.index[net.load.bus == bus].tolist()
        assert len(ids) == 1 and net.load.at[ids[0], "p_mw"] > 0
        load_ids[bus] = ids[0]
        ratios[bus] = net.load.at[ids[0], "q_mvar"] / net.load.at[ids[0], "p_mw"]
    base_residual = power_flow(net)
    base = {"active_load_mw": float(net.load.p_mw.sum()),
            "reactive_load_mvar": float(net.load.q_mvar.sum()),
            "v_min_pu": float(net.res_bus.vm_pu.min()),
            "v_max_pu": float(net.res_bus.vm_pu.max()),
            "pcc_import_mw": float(net.res_ext_grid.p_mw.sum()),
            "loss_mw": float(net.res_line.pl_mw.sum()),
            "balance_p_mw": base_residual[0], "balance_q_mvar": base_residual[1]}
    day_summaries, arrays = [], {}
    with np.load(DATA / "bus_active_load_mw.npz", allow_pickle=False) as archive:
        ordered = [manifest["anchor_date"]] + [d for d in sorted(archive.files)
                                              if d != manifest["anchor_date"]]
        for date in ordered:
            p = archive[date]
            q = p * ratios[None, :]
            voltages, currents, imports, losses, residuals = [], [], [], [], []
            for period in range(96):
                for bus, load_id in load_ids.items():
                    net.load.at[load_id, "p_mw"] = p[period, bus]
                    net.load.at[load_id, "q_mvar"] = q[period, bus]
                residuals.append(power_flow(net))
                voltages.append(net.res_bus.vm_pu.to_numpy().copy())
                currents.append(net.res_line.i_ka.to_numpy().copy())
                imports.append(float(net.res_ext_grid.p_mw.sum()))
                losses.append(float(net.res_line.pl_mw.sum()))
            v, current = np.array(voltages), np.array(currents)
            arrays.update({f"{date}|p_mw": p, f"{date}|q_mvar_assumed": q,
                           f"{date}|voltage_pu": v, f"{date}|line_current_ka": current,
                           f"{date}|pcc_import_mw": np.array(imports),
                           f"{date}|loss_mw": np.array(losses),
                           f"{date}|balance_pq": np.array(residuals)})
            summary = {"date": date, "converged_periods": 96,
                       "load_peak_mw": float(p.sum(axis=1).max()),
                       "assumed_q_peak_mvar": float(q.sum(axis=1).max()),
                       "v_min_pu": float(v.min()), "v_max_pu": float(v.max()),
                       "minimum_voltage_bus_zero_based": int(np.unravel_index(v.argmin(), v.shape)[1]),
                       "minimum_voltage_period": int(np.unravel_index(v.argmin(), v.shape)[0]),
                       "pcc_peak_import_mw": max(imports), "loss_energy_mwh": float(sum(losses) * .25),
                       "max_abs_balance_residual": float(abs(np.array(residuals)).max())}
            for lower, label in [(.93, "primary"), (.95, "strict")]:
                outside = (v < lower - 1e-9) | (v > 1.05 + 1e-9)
                summary[f"{label}_violating_periods"] = int(outside.any(axis=1).sum())
                summary[f"{label}_violating_bus_periods"] = int(outside.sum())
            day_summaries.append(summary)
            print(json.dumps(summary), flush=True)
            write_json(OUTPUT / "progress.json", day_summaries)
    arrays["native_bus_q_over_p"] = ratios
    np.savez_compressed(OUTPUT / "ac_load_only_results.npz", **arrays)
    with (OUTPUT / "day_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(day_summaries[0]))
        writer.writeheader()
        writer.writerows(day_summaries)
    write_json(OUTPUT / "manifest.json", {
        "verdict": "AC_DIAGNOSTIC_COMPLETE", "model": "Native pandapower case33bw, forced-service load only",
        "network_parameters_modified": False, "slack_voltage_modified": False,
        "b0_static_reference": base, "day_summaries": day_summaries,
        "reactive_power": "Assumed bus-native Q0/P0 applied to mapped measured active power",
        "real_reactive_power": False, "der_or_storage_dispatched": False,
        "thermal_limits_qualified": False, "thermal_congestion_conclusion": None,
        "market_or_price_qualification": False, "power_flow_count": 289,
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ["numpy", "scipy", "pandas", "pandapower", "gurobipy"]},
        "inputs": {str(path.relative_to(ROOT)): sha(path) for path in
                   [Path(__file__), TASK / "PHYSICS_SPEC.md", DATA / "manifest.json",
                    DATA / "bus_active_load_mw.npz", TASK / "evidence/verification_final.json"]},
        "outputs": {path.name: sha(path) for path in OUTPUT.iterdir() if path.is_file()},
    })


if __name__ == "__main__":
    main()
