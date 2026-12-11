"""Check archived AC diagnostics and independently reproduce worst periods."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as networks

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "reports/load_selection_2026-11-13"
OUTPUT = TASK / "evidence/physics"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    for name, expected in manifest["inputs"].items():
        assert sha(ROOT / name) == expected
    for name, expected in manifest["outputs"].items():
        assert sha(OUTPUT / name) == expected
    original = pp.from_json(str(OUTPUT / "case33bw_original.json"))
    reference = networks.case33bw()
    for table in ["bus", "line", "load", "ext_grid", "switch", "shunt", "sgen", "gen", "storage"]:
        assert original[table].equals(reference[table]), f"Changed native network table: {table}"
    evidence = []
    with np.load(OUTPUT / "ac_load_only_results.npz", allow_pickle=False) as results:
        with np.load(TASK / "evidence/selection_extended/bus_active_load_mw.npz", allow_pickle=False) as loads:
            for summary in manifest["day_summaries"]:
                date = summary["date"]
                p, q = results[f"{date}|p_mw"], results[f"{date}|q_mvar_assumed"]
                assert np.array_equal(p, loads[date])
                native_ratio = np.zeros(33)
                for index, row in reference.load.iterrows():
                    native_ratio[int(row.bus)] = row.q_mvar / row.p_mw
                assert np.array_equal(q, p * native_ratio[None, :])
                assert np.array_equal(native_ratio, results["native_bus_q_over_p"])
                v = results[f"{date}|voltage_pu"]
                assert v.shape == (96, 33) and np.isfinite(v).all()
                assert np.max(abs(results[f"{date}|balance_pq"])) < 1e-7
                assert np.max(abs(results[f"{date}|pcc_import_mw"] - p.sum(axis=1)
                                  - results[f"{date}|loss_mw"])) < 1e-7
                assert float(v.min()) == summary["v_min_pu"]
                for lower, label in [(.93, "primary"), (.95, "strict")]:
                    violations = (v < lower - 1e-9) | (v > 1.05 + 1e-9)
                    assert int(violations.any(axis=1).sum()) == summary[f"{label}_violating_periods"]
                period = summary["minimum_voltage_period"]
                net = networks.case33bw()
                for index, row in net.load.iterrows():
                    bus = int(row.bus)
                    net.load.at[index, "p_mw"] = p[period, bus]
                    net.load.at[index, "q_mvar"] = q[period, bus]
                pp.runpp(net, numba=False, tolerance_mva=1e-10, init="flat",
                         calculate_voltage_angles=True, max_iteration=50)
                delta = float(abs(net.res_bus.vm_pu.to_numpy() - v[period]).max())
                assert net.converged and delta < 1e-10
                assert np.max(abs(net.res_line.i_ka.to_numpy() - results[f"{date}|line_current_ka"][period])) < 1e-10
                evidence.append({"date": date, "period": period, "voltage_difference_pu": delta})
    output = {"verdict": "PASS_AC_DIAGNOSTIC_RECONCILIATION",
              "network_matches_native_case33bw": True,
              "all_288_period_arrays_checked": True,
              "three_worst_periods_reproduced": evidence,
              "primary_voltage_band_satisfied_load_only": False,
              "market_feasibility_tested": False,
              "input_manifest_sha256": sha(OUTPUT / "manifest.json"),
              "verifier_sha256": sha(__file__)}
    target = OUTPUT / "verification.json"
    if target.exists():
        assert json.loads(target.read_text()) == output
    else:
        target.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
