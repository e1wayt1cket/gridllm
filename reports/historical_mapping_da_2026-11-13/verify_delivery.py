"""Independently reconcile historical mapping and archived operating dispatches."""

import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandapower as pp
import pandapower.networks as networks

ROOT = Path(__file__).resolve().parents[2]
TASK = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_frozen():
    count = 0
    for name in ["load_selection_2026-11-13", "multi_user_load_2026-11-13", "local_da_clearing_2026-11-13"]:
        path = ROOT / "reports" / name / "delivery_manifest.json"
        record = read(path)
        for key, value in record["files"].items():
            expected = value if isinstance(value, str) else value.get("sha256")
            if expected is not None:
                assert digest(ROOT / key) == expected, key
                count += 1
    return count


def verify_mapping(folder):
    context = read(folder / "context.json")
    mapping = read(folder / "historical_source_mapping.json")
    with (ROOT / "reports/multi_user_load_2026-11-13/evidence/source_bus_mapping.csv").open(encoding="utf-8-sig") as stream:
        origins = {row["source_id"]: int(row["bus_zero_based"]) for row in csv.DictReader(stream)}
    with (ROOT / "data/processed/industry_meter_bus_map_v2.csv").open(encoding="utf-8-sig") as stream:
        historical = {row["user_id"]: row for row in csv.DictReader(stream)}
    with np.load(ROOT / "reports/multi_user_load_2026-11-13/evidence/bus_active_load_mw.npz", allow_pickle=False) as archive:
        source = archive["2022-12-22"].copy()
    expected = np.zeros_like(source)
    for row in mapping:
        historic = historical[row["user_id"]]
        assert row["source_id"] in historic["meter_ids"].split(";")
        b = int(historic["destination_bus"])
        assert b == int(row["bus_zero_based"])
        expected[:, b] += source[:, origins[row["source_id"]]]
    assert len(mapping) == 31 and len(context["excluded_sources"]) == 1
    excluded = context["excluded_sources"][0]
    assert historical[excluded["user_id"]]["candidate_status"] == "unmapped"
    with np.load(folder / "loads.npz", allow_pickle=False) as archive:
        p, q = archive["active_load_mw"].copy(), archive["reactive_load_mvar"].copy()
    np.testing.assert_allclose(p, expected, atol=1e-12, rtol=0)
    native = networks.case33bw()
    ratio = np.zeros(33)
    for _, row in native.load.iterrows():
        ratio[int(row.bus)] = row.q_mvar / row.p_mw
    if "load_power_factor" in context:
        ratio[:] = np.tan(np.arccos(context["load_power_factor"]))
    np.testing.assert_allclose(q, p * ratio[None, :], atol=1e-12, rtol=0)
    assert (p.max(axis=0) > 0).sum() == 15
    return p, q


def branch_data():
    net = networks.case33bw()
    opened = {int(row.element) for _, row in net.switch.iterrows() if row.et == "l" and not row.closed}
    pending = [(int(i), int(row.from_bus), int(row.to_bus)) for i, row in net.line.iterrows()
               if row.in_service and int(i) not in opened]
    reached, ordered = {0}, []
    while pending:
        changed = False
        for item in pending.copy():
            i, a, b = item
            if (a in reached) != (b in reached):
                if b in reached:
                    a, b = b, a
                reached.add(b)
                ordered.append((i, a, b))
                pending.remove(item)
                changed = True
        assert changed
    r = np.array([net.line.at[i, "r_ohm_per_km"] * net.line.at[i, "length_km"] / 12.66**2 for i, _, _ in ordered])
    x = np.array([net.line.at[i, "x_ohm_per_km"] * net.line.at[i, "length_km"] / 12.66**2 for i, _, _ in ordered])
    return ordered, r, x


def verify_case(folder, case, p, q, capacity=None):
    name = case["case"]
    result = read(folder / f"{name}.json")
    assert case["solver_status_name"] in {"INFEASIBLE", "OPTIMAL"}
    assert case["qualified_for_settlement"] is False
    log = (folder / f"{name}.log").read_text(encoding="utf-8")
    binary_counts = [int(value) for value in re.findall(r"\((\d+) binary\)", log)]
    assert binary_counts and max(binary_counts) == 0, name
    if case["solver_status_name"] == "INFEASIBLE":
        assert result["dispatch"]["solution_count"] == 0
        assert not (folder / f"{name}_settlement.json").exists()
        return {"case": name, "status": "INFEASIBLE_NO_SETTLEMENT", "log_binary_variables": 0}
    with np.load(folder / f"{name}.npz", allow_pickle=False) as archive:
        arrays = {key.removeprefix("result/dispatch/"): archive[key].copy()
                  for key in archive.files if key.startswith("result/dispatch/")}
    shed = arrays["shed_mw"]
    np.testing.assert_allclose(arrays["served_mw"], p - shed, atol=1e-9)
    np.testing.assert_allclose(arrays["shed_q_mvar"], np.divide(q, p, out=np.zeros_like(q), where=p > 0) * shed, atol=1e-9)
    assert shed.min() >= -1e-6 and (shed - p).max() <= 1e-6
    assert abs(shed.sum() * .25 - case["shed_mwh"]) < 1e-8
    minimum = result.get("minimum_shedding_stage", {"shed_mwh": 0.})["shed_mwh"]
    assert case["shed_mwh"] <= minimum + 1.01e-6
    residual_p, residual_q = -(p - shed), -(q - arrays["shed_q_mvar"])
    injections_p, injections_q = np.zeros_like(p), np.zeros_like(q)
    for b in [9, 14, 17, 27]:
        nm = f"ESS{b}"
        ch, dis, energy = [arrays[f"{key}/{nm}"] for key in ["charge", "discharge", "energy"]]
        assert min(ch.min(), dis.min()) >= -1e-6 and max(ch.max(), dis.max()) <= .4 + 1e-6
        assert np.minimum(ch, dis).max() <= 1e-6
        np.testing.assert_allclose(np.diff(energy), .25 * (.92 * ch - dis / .92), atol=1e-7)
        assert abs(energy[0] - .8) < 1e-7 and energy.min() >= .16 - 1e-7 and energy.max() <= 1.44 + 1e-7
        injections_p[:, b] += dis - ch
    for key, values in arrays.items():
        if key.startswith("generation/"):
            nm = key.split("/")[1]
            b = (32 if nm == "EXTERNAL33" else int(nm[5:]) if nm.startswith("Q_ESS")
                 else int(nm[2:] if nm.startswith("PV") else nm[4:]))
            injections_p[:, b] += values
            injections_q[:, b] += arrays[f"generator_q/{nm}"]
            if name.endswith("qbounded") or capacity is not None:
                active = arrays[f"discharge/{nm[2:]}"] - arrays[f"charge/{nm[2:]}"] if nm.startswith("Q_ESS") else values
                s = (.44 if nm.startswith("Q_ESS") else .33 if nm.startswith("PV")
                     else capacity + 1e-6 if nm == "EXTERNAL33" else 1.1)
                assert (active**2 + arrays[f"generator_q/{nm}"]**2 - s*s).max() < 1e-6
            else:
                assert abs(arrays[f"generator_q/{nm}"]).max() <= 1e-7
    residual_p += injections_p
    residual_q += injections_q
    residual_p[:, 0] += arrays["pcc_mw"]
    residual_q[:, 0] += arrays["qcc_mvar"]
    ordered, r, x = branch_data()
    max_drop, max_cone = 0., 0.
    for l, (_, a, b) in enumerate(ordered):
        bp, bq, current = arrays["branch_p"][:, l], arrays["branch_q"][:, l], arrays["current_sq"][:, l]
        residual_p[:, a] -= bp
        residual_q[:, a] -= bq
        residual_p[:, b] += bp - r[l] * current
        residual_q[:, b] += bq - x[l] * current
        drop = arrays["voltage_sq"][:, b] - arrays["voltage_sq"][:, a] + 2*(r[l]*bp + x[l]*bq) - (r[l]**2 + x[l]**2)*current
        max_drop = max(max_drop, float(abs(drop).max()))
        max_cone = max(max_cone, float(abs(arrays["voltage_sq"][:, a]*current - bp*bp - bq*bq).max()))
    max_p, max_q = float(abs(residual_p).max()), float(abs(residual_q).max())
    assert max(max_p, max_q, max_drop, max_cone) < 1e-6
    voltage = np.sqrt(arrays["voltage_sq"])
    assert voltage.min() >= .93 - 1e-6 and voltage.max() <= 1.05 + 1e-6
    t = int(np.argmin(voltage.min(axis=1)))
    net = networks.case33bw()
    net.load.drop(net.load.index, inplace=True)
    for b in range(1, 33):
        pp.create_load(net, b, p_mw=float(p[t, b] - shed[t, b] - injections_p[t, b]),
                       q_mvar=float(q[t, b] - arrays["shed_q_mvar"][t, b] - injections_q[t, b]))
    pp.runpp(net, numba=False, tolerance_mva=1e-10, max_iteration=100)
    voltage_error = float(abs(net.res_bus.vm_pu.to_numpy() - voltage[t]).max())
    pcc_error = abs(float(net.res_ext_grid.p_mw.sum()) - arrays["pcc_mw"][t])
    assert net.converged and voltage_error < 1e-5 and pcc_error < 1e-5
    return {"case": name, "status": "PASS_DISPATCH_RECONCILIATION", "periods": 96,
            "shed_mwh": float(shed.sum() * .25), "p_balance_max_mw": max_p,
            "q_balance_max_mvar": max_q, "cone_gap_max_mw2": max_cone,
            "pandapower_voltage_difference_max_pu": voltage_error,
            "pandapower_pcc_difference_mw": pcc_error, "log_binary_variables": 0}


def main():
    count = verify_frozen()
    reports = []
    for name in ["evidence", "historical_pf_evidence"]:
        folder = TASK / name
        manifest = read(folder / "manifest.json")
        for key, expected in manifest["inputs"].items():
            assert digest(ROOT / key) == expected, key
        for key, expected in manifest["outputs"].items():
            assert digest(folder / key) == expected, key
        p, q = verify_mapping(folder)
        cases = read(folder / "summary.json")["cases"]
        reports.append({"q_basis_folder": name, "cases": [verify_case(folder, case, p, q) for case in cases]})
    capacity_folder = TASK / "capacity_evidence"
    manifest = read(capacity_folder / "manifest.json")
    for key, expected in manifest["inputs"].items():
        assert digest(ROOT / key) == expected, key
    for key, expected in manifest["outputs"].items():
        assert digest(capacity_folder / key) == expected, key
    capacities = []
    for basis, folder_name in [("native_node", "evidence"), ("historical_pf", "historical_pf_evidence")]:
        record = read(capacity_folder / f"{basis}.json")
        assert record["capacity_status"] == "OPTIMAL"
        capacity = record["minimum_capacity_mvar"]
        assert 0 <= capacity - record["capacity_bound_mvar"] <= 2e-6
        p, q = verify_mapping(TASK / folder_name)
        case = {"case": basis, "qualified_for_settlement": False,
                "solver_status_name": "OPTIMAL", "shed_mwh": 0.}
        check = verify_case(capacity_folder, case, p, q, capacity)
        check["diagnostic_min_capacity_mvar"] = capacity
        capacities.append(check)
    record = {"verdict": "PASS_HISTORICAL_MAPPING_AND_OPERATING_RECONCILIATION",
              "original_delivery_files_unchanged": count, "runs": reports,
              "capacity_diagnostics": capacities,
              "verifier_sha256": digest(Path(__file__))}
    (TASK / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
