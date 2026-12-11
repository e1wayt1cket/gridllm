"""Independently verify candidate dispatch, bid stress, AC replay and ledgers."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandapower as pp
import pandapower.networks as networks

ROOT = Path(__file__).resolve().parents[2]
TASK = Path(__file__).resolve().parent
OUT = TASK / "evidence"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_files():
    unique = {}
    for folder in ["load_selection_2026-11-13", "multi_user_load_2026-11-13",
                   "local_da_clearing_2026-11-13", "historical_mapping_da_2026-11-13"]:
        manifest = ROOT / "reports" / folder / "delivery_manifest.json"
        for key, value in read(manifest)["files"].items():
            expected = value if isinstance(value, str) else value.get("sha256")
            if expected:
                assert digest(ROOT / key) == expected, key
                unique[key] = expected
    return len(unique)


def branches():
    net = networks.case33bw()
    opened = {int(row.element) for _, row in net.switch.iterrows() if row.et == "l" and not row.closed}
    pending = [(int(i), int(row.from_bus), int(row.to_bus)) for i, row in net.line.iterrows()
               if row.in_service and int(i) not in opened]
    reached, ordered = {0}, []
    while pending:
        progress = False
        for edge in pending.copy():
            i, a, b = edge
            if (a in reached) != (b in reached):
                if b in reached:
                    a, b = b, a
                ordered.append((i, a, b))
                reached.add(b)
                pending.remove(edge)
                progress = True
        assert progress
    r = np.array([net.line.at[i, "r_ohm_per_km"] * net.line.at[i, "length_km"] / 12.66**2 for i, _, _ in ordered])
    x = np.array([net.line.at[i, "x_ohm_per_km"] * net.line.at[i, "length_km"] / 12.66**2 for i, _, _ in ordered])
    return ordered, r, x


def load_arrays(path, prefix):
    with np.load(path, allow_pickle=False) as archive:
        return {key[len(prefix):]: archive[key].copy() for key in archive.files if key.startswith(prefix)}


def generator_bus(name):
    if name == "EXTERNAL33":
        return 32
    if name.startswith("Q_ESS"):
        return int(name[5:])
    return int(name[2:] if name.startswith("PV") else name[4:])


def audit_arrays(inputs, a, terminal_equal):
    p, q = inputs["active_load_mw"], inputs["reactive_load_mvar"]
    shed, shed_q = a["shed_mw"], a["shed_q_mvar"]
    np.testing.assert_allclose(a["served_mw"], p - shed, atol=1e-8)
    np.testing.assert_allclose(shed_q, np.divide(q, p, out=np.zeros_like(q), where=p > 0) * shed, atol=1e-8)
    assert shed.min() >= -1e-6 and (shed - p).max() <= 1e-6
    ip, iq = np.zeros_like(p), np.zeros_like(q)
    for name in ["ESS9", "ESS14", "ESS17", "ESS27"]:
        b = int(name[3:])
        ch, dis, energy = [a[f"{kind}/{name}"] for kind in ["charge", "discharge", "energy"]]
        assert min(ch.min(), dis.min()) >= -1e-6
        assert (ch - inputs[f"bid/{name}/charge_quantity_mw"]).max() < 1e-6
        assert (dis - inputs[f"bid/{name}/discharge_quantity_mw"]).max() < 1e-6
        assert np.minimum(ch, dis).max() < 1e-6
        np.testing.assert_allclose(np.diff(energy), .25*(.92*ch - dis/.92), atol=1e-7)
        assert abs(energy[0] - .8) < 1e-7 and energy.min() >= .16-1e-7 and energy.max() <= 1.44+1e-7
        if terminal_equal:
            assert abs(energy[-1] - energy[0]) < 1e-7
        ip[:, b] += dis - ch
    for key in [key for key in a if key.startswith("generation/")]:
        name = key.split("/")[1]
        b = generator_bus(name)
        active, reactive = a[key], a[f"generator_q/{name}"]
        assert active.min() >= -1e-6 and (active - inputs[f"available/{name}"]).max() < 1e-6
        ip[:, b] += active
        iq[:, b] += reactive
        if name == "EXTERNAL33":
            assert reactive.min() >= -1e-6 and reactive.max() <= .5 + 1e-6
        else:
            rating = .44 if name.startswith("Q_ESS") else .33 if name.startswith("PV") else 1.1
            power = a[f"discharge/{name[2:]}"] - a[f"charge/{name[2:]}"] if name.startswith("Q_ESS") else active
            assert (power*power + reactive*reactive - rating*rating).max() < 1e-6
    rp, rq = -(p - shed) + ip, -(q - shed_q) + iq
    rp[:, 0] += a["pcc_mw"]
    rq[:, 0] += a["qcc_mvar"]
    assert a["pcc_mw"].min() >= -2.5 - 1e-6
    ordered, r, x = branches()
    drop_error, cone_error = 0., 0.
    for l, (_, b0, b1) in enumerate(ordered):
        bp, bq, current = a["branch_p"][:, l], a["branch_q"][:, l], a["current_sq"][:, l]
        assert current.min() >= -1e-6
        rp[:, b0] -= bp
        rq[:, b0] -= bq
        rp[:, b1] += bp - r[l]*current
        rq[:, b1] += bq - x[l]*current
        gap = a["voltage_sq"][:, b0]*current - bp*bp - bq*bq
        drop = a["voltage_sq"][:, b1] - a["voltage_sq"][:, b0] + 2*(r[l]*bp + x[l]*bq) - (r[l]**2+x[l]**2)*current
        cone_error = max(cone_error, float(abs(gap).max()))
        drop_error = max(drop_error, float(abs(drop).max()))
    pe, qe = float(abs(rp).max()), float(abs(rq).max())
    assert max(pe, qe, drop_error, cone_error) < 1e-6
    voltage = np.sqrt(a["voltage_sq"])
    assert voltage.min() >= .93 - 1e-6 and voltage.max() <= 1.05 + 1e-6
    np.testing.assert_allclose(voltage[:, 0], 1., atol=1e-7)
    t = int(np.argmin(voltage.min(axis=1)))
    net = networks.case33bw()
    net.load.drop(net.load.index, inplace=True)
    for b in range(1, 33):
        pp.create_load(net, b, p_mw=float(p[t,b]-shed[t,b]-ip[t,b]), q_mvar=float(q[t,b]-shed_q[t,b]-iq[t,b]))
    pp.runpp(net, numba=False, tolerance_mva=1e-10, max_iteration=100)
    v_error = float(abs(net.res_bus.vm_pu.to_numpy() - voltage[t]).max())
    pcc_error = float(abs(net.res_ext_grid.p_mw.sum() - a["pcc_mw"][t]))
    assert net.converged and max(v_error, pcc_error) < 1e-5
    objective = float(np.dot(inputs["external_price_cny_mwh"], a["pcc_mw"]) * .25)
    for name in ["ESS9", "ESS14", "ESS17", "ESS27"]:
        objective += float(np.dot(inputs[f"bid/{name}/discharge_price_cny_mwh"], a[f"discharge/{name}"])*.25
                           - np.dot(inputs[f"bid/{name}/charge_price_cny_mwh"], a[f"charge/{name}"])*.25)
    return {"p_balance_max_mw": pe, "q_balance_max_mvar": qe, "cone_gap_max_mw2": cone_error,
            "pandapower_voltage_difference_max_pu": v_error, "pandapower_pcc_difference_mw": pcc_error,
            "shed_mwh": float(shed.sum()*.25), "independent_objective_cny": objective}


def ledger_check(folder, inputs, arrays, ledger):
    price = arrays["lmp_cny_mwh"]
    expected_cash, degradation_total = 0., 0.
    for name in ["ESS9", "ESS14", "ESS17", "ESS27"]:
        b = int(name[3:])
        ch, dis, energy = [arrays[f"{kind}/{name}"] for kind in ["charge", "discharge", "energy"]]
        revenue = float(np.dot(price[:, b], dis)*.25)
        purchase = float(np.dot(price[:, b], ch)*.25)
        degradation = float((ch+dis).sum()*.25*100.)
        inventory = float((energy[-1]-energy[0])*inputs["external_price_cny_mwh"][-1])
        values = ledger["units"][name]
        for key, value in {"revenue_cny": revenue, "purchase_cny": purchase,
                           "degradation_cny": degradation, "inventory_value_cny": inventory,
                           "economic_payoff_cny": revenue-purchase-degradation+inventory}.items():
            assert abs(values[key]-value) < 1e-6, (name,key)
        expected_cash += revenue-purchase
        degradation_total += degradation
    generator_cash = 0.
    for key in [key for key in arrays if key.startswith("generation/")]:
        name = key.split("/")[1]
        value = float(np.dot(price[:, generator_bus(name)], arrays[key])*.25)
        assert abs(ledger["generators"][name]["revenue_cny"]-value) < 1e-6
        generator_cash += value
    consumer = float((price*inputs["active_load_mw"]).sum()*.25)
    external = float(np.dot(inputs["external_price_cny_mwh"], arrays["pcc_mw"])*.25)
    closure = consumer-expected_cash-generator_cash-external-ledger["operator_residual_cny"]
    assert abs(closure) < 1e-6
    assert abs(ledger["real_system_cost_cny"]-external-degradation_total) < 1e-6
    return {"cash_closure_residual_cny": closure, "unit_payoffs_independently_recomputed": 4,
            "reactive_service_and_capital_costs_included": False}


def pricing_runs():
    reports = []
    ordered, _, _ = branches()
    for name in ["pricing_retry", "pricing_refine"]:
        folder = TASK / name
        manifest = read(folder / "manifest.json")
        for path, expected in manifest["inputs"].items():
            assert digest(ROOT / path) == expected, path
        for path, expected in manifest["outputs"].items():
            assert digest(folder / path) == expected, path
        summary = read(folder / "summary.json")
        assert not summary["qualified_for_settlement"]
        assert not (folder / "settlement.json").exists()
        for attempt in summary["attempts"]:
            target = folder / f"attempt{attempt['attempt']}"
            record = read(target / "result.json")
            result = record["pricing"]
            assert not record["qualified_for_settlement"]
            assert result["solver_status_name"] == attempt["solver_status"]
            report = {"run": name, "attempt": attempt["attempt"],
                      "solver_status": attempt["solver_status"], "settlement_written": False}
            if result["optimal"]:
                arrays = load_arrays(target / "result.npz", "result/pricing/")
                gaps = [abs(arrays["voltage_sq"][:, b0] * arrays["current_sq"][:, l]
                            - arrays["branch_p"][:, l]**2 - arrays["branch_q"][:, l]**2).max()
                        for l, (_, b0, _) in enumerate(ordered)]
                gap = float(max(gaps))
                assert gap > 1e-6
                assert not record["pricing_audit"]["passed"]
                report["independent_cone_gap_max_mw2"] = gap
                report["cone_tightness_gate_passed"] = False
            else:
                assert result["solver_status_name"] == "NUMERIC"
                assert "lmp_cny_mwh" not in result
            reports.append(report)
    return reports


def main():
    count = frozen_files()
    manifest = read(OUT / "manifest.json")
    for path, expected in manifest["inputs"].items():
        assert digest(ROOT/path) == expected, path
    for path, expected in manifest["outputs"].items():
        assert digest(OUT/path) == expected, path
    summary = read(OUT / "summary.json")
    with np.load(ROOT/"reports/historical_mapping_da_2026-11-13/historical_pf_evidence/loads.npz", allow_pickle=False) as archive:
        frozen_p, frozen_q = archive["active_load_mw"].copy(), archive["reactive_load_mvar"].copy()
    reports = []
    for case in summary["cases"]:
        folder = OUT / case["case"]
        inputs = load_arrays(folder/"inputs.npz", "")
        np.testing.assert_array_equal(inputs["active_load_mw"], frozen_p)
        np.testing.assert_array_equal(inputs["reactive_load_mvar"], frozen_q)
        config = read(folder/"case.json")
        for stage in ["full_service", "emergency"]:
            if not (folder/f"{stage}.json").exists():
                continue
            record = read(folder/f"{stage}.json")
            result = record.get("dispatch", record.get("minimum_shedding_stage", {}))
            log = (folder/f"{stage}.log").read_text(encoding="utf-8")
            binary = [int(v) for v in re.findall(r"\((\d+) binary\)", log)]
            assert binary and max(binary)==0
            report = {"case": case["case"], "stage": stage, "status": result["solver_status_name"], "binary_variables": 0}
            if result["optimal"]:
                arrays = load_arrays(folder/f"{stage}.npz", "result/dispatch/")
                check = audit_arrays(inputs, arrays, config["terminal_soc_equal"])
                assert abs(check["independent_objective_cny"]-result["clearing_objective"]) < .002
                if stage == "full_service":
                    assert check["shed_mwh"] < 1e-7
                else:
                    minimum = record["minimum_shedding_stage"]["shed_mwh"]
                    assert check["shed_mwh"] <= minimum+1.01e-6
                report.update(check)
            reports.append(report)
    pricing_report = {"status": "NOT_TESTED", "settlement_written": False}
    folder = OUT / "reference"
    if (folder/"pricing.json").exists():
        record = read(folder/"pricing.json")
        pricing_report["status"] = record["price_qualification"]
        if "pricing" in record and record["pricing"]["optimal"]:
            inputs = load_arrays(folder/"inputs.npz", "")
            arrays = load_arrays(folder/"pricing.npz", "result/pricing/")
            pricing_report["audit"] = audit_arrays(inputs, arrays, False)
        if record["qualified_for_settlement"]:
            assert record["price_qualification"]=="SMOOTH_PASS" and record["idle_direction_stable"]
            assert all(item["smooth_pass"] for item in record["price_probes"])
            pricing_report["ledger"] = ledger_check(folder, inputs, arrays, read(folder/"settlement.json"))
            pricing_report["settlement_written"] = True
        else:
            assert not (folder/"settlement.json").exists()
    result = {"verdict": "PASS_CANDIDATE_ARCHIVE_RECONCILIATION", "frozen_unique_files_unchanged": count,
              "cases": reports, "pricing": pricing_report, "pricing_retries": pricing_runs(),
              "verifier_sha256": digest(Path(__file__))}
    (TASK/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
