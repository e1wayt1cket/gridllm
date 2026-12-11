"""Archive the multiple-user revision without altering prior evidence."""

from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

from multi_user_selection import aggregate_sources, assign_sources, select_peak

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "reports/load_selection_2026-11-13"
sys.path.insert(0, str(OLD / "prototype"))
import search_loads as prior
import select_real_loads as source

TASK = ROOT / "reports/multi_user_load_2026-11-13"
OUTPUT = TASK / "evidence"


def evaluate(ids, dates, metadata, curves):
    assignment = assign_sources(ids)
    anchor_users = {key: next(r["user_id"] for (d, k), r in metadata.items()
                              if k == key) for key in ids}
    metrics, retained = [], {}
    for date in dates:
        source.require_train(date, set(dates))
        missing = [key for key in ids if (date, key) not in metadata]
        row = {"date": date, "missing_sources": ";".join(missing), "peak_mw": "",
               "energy_mwh": "", "retained": False, "reason": "missing_sources"}
        if not missing:
            current = {key: curves[f"{date}|{key}"] for key in ids}
            users = {key: metadata[(date, key)]["user_id"] for key in ids}
            assert users == anchor_users
            matrix = aggregate_sources(current, users, assignment)
            peak = float(matrix.sum(axis=1).max())
            keep = source.LOWER <= peak <= source.UPPER
            row.update(peak_mw=peak, energy_mwh=float(matrix.sum() * .25),
                       retained=keep, reason="PASS" if keep else "peak_outside_frozen_range")
            if keep:
                retained[date] = matrix
        metrics.append(row)
    return metrics, retained


def main():
    prior.assert_inputs()
    old_delivery = json.loads((OLD / "delivery_manifest.json").read_text())
    for name, evidence in old_delivery["files"].items():
        assert source.digest(ROOT / name) == evidence["sha256"], f"Changed prior artifact: {name}"
    OUTPUT.mkdir(exist_ok=False)
    dates = source.allowed_dates()
    metadata_rows = prior.read_csv(prior.POOL / "meter_sources.csv")
    metadata = {(r["date"], r["source_id"]): r for r in metadata_rows}
    curves = {}
    with np.load(prior.POOL / "meter_curves_train.npz", allow_pickle=False) as archive:
        for key in archive.files:
            source.require_train(key.split("|")[0], set(dates))
            curves[key] = archive[key]
    trials = json.loads((OLD / "evidence/selection_extended/search_trials.json").read_text())
    bound_rows = []
    for date in dates:
        records = [r for r in trials if r["date"] == date]
        count_bound = next((r for r in records if r["stage"] == "count_bound"), None)
        if count_bound:
            maximum = count_bound["distinct_users"]
            kind = "Distinct eligible users give a source-count upper bound"
        else:
            solved = next(r for r in records if r["stage"] == "maximum_coverage")
            assert solved["proved_optimal"] and solved["status"] == 0
            assert abs(solved["mip_dual_bound"] + solved["selected_count"]) < 1e-7
            maximum = solved["selected_count"]
            kind = "Proven MILP maximum with nonnegative coincident load below upper limit"
        bound_rows.append({"date": date, "maximum_distinct_sources_or_upper_bound": maximum,
                           "more_than_32_feasible": maximum > 32, "evidence": kind})
    source.write_csv(OUTPUT / "source_count_bounds.csv", bound_rows)
    # Equality and a lower bound define the same feasible source sets when the
    # independently archived maximum cardinality is no greater than 32.
    candidates = json.loads((OLD / "evidence/selection_extended/candidate_sets.json").read_text())
    reuse = []
    for candidate in candidates:
        maximum = next(r["maximum_distinct_sources_or_upper_bound"] for r in bound_rows
                       if r["date"] == candidate["anchor_date"])
        if maximum != 32 or not candidate["anchor_peak_optimal"]:
            raise ValueError("A relaxed date requires a new bounded peak search")
        reuse.append({"date": candidate["anchor_date"], "reason":
                      "At least 32 and exactly 32 are equivalent under proven maximum 32",
                      "source_count": len(candidate["source_ids"])})
    if any(r["more_than_32_feasible"] for r in bound_rows):
        raise ValueError("New candidate generation is required for dates admitting extra users")
    anchor = "2022-12-22"
    ids = sorted(key for (date, key), row in metadata.items()
                 if date == anchor and 0 < float(row["peak_mw"]) <= source.UPPER)
    users = [metadata[(anchor, key)]["user_id"] for key in ids]
    matrix = np.column_stack([curves[f"{anchor}|{key}"] for key in ids])
    chosen, info = select_peak(matrix, users)
    if chosen is None:
        raise ValueError("Relaxed anchor solve returned no feasible incumbent")
    new_ids = sorted(ids[index] for index in chosen)
    metrics, matrices = evaluate(new_ids, dates, metadata, curves)
    info.update(anchor_date=anchor, source_ids=new_ids,
                retained_dates=sorted(matrices))
    source.write_json(OUTPUT / "relaxed_anchor_solve.json", info)
    if not any(c["source_ids"] == new_ids for c in candidates):
        candidates.append({"anchor_date": anchor, "source_ids": new_ids,
                           "anchor_peak_mw": info["peak_mw"],
                           "anchor_peak_error_mw": abs(info["peak_mw"] - source.TARGET),
                           "anchor_peak_optimal": info["proved_optimal"],
                           "retained_dates": sorted(matrices), "retained_day_count": len(matrices)})
    best = min(candidates, key=lambda c: (-c["retained_day_count"], c["anchor_peak_error_mw"],
               len(c["source_ids"]), c["source_ids"], c["anchor_date"]))
    frozen, anchor = best["source_ids"], best["anchor_date"]
    metrics, matrices = evaluate(frozen, dates, metadata, curves)
    assignment = assign_sources(frozen)
    mapping = [{"source_id": key, "user_id": metadata[(anchor, key)]["user_id"],
                "bus_zero_based": assignment[key], "bus_one_based": assignment[key] + 1,
                "industry": metadata[(anchor, key)]["industry"], "source_kind": "individual_meter"}
               for key in frozen]
    source.write_csv(OUTPUT / "source_bus_mapping.csv", mapping)
    source.write_csv(OUTPUT / "date_coverage.csv", metrics)
    np.savez_compressed(OUTPUT / "bus_active_load_mw.npz", **matrices)
    source.write_csv(OUTPUT / "selected_meter_days.csv",
                     [metadata[(date, key)] for date in sorted(matrices) for key in frozen])
    source.write_json(OUTPUT / "candidate_sets.json", candidates)
    source.write_json(OUTPUT / "reused_optimal_candidates.json", reuse)
    bus_counts = collections.Counter(assignment.values())
    inputs = [TASK / "SPEC.md", Path(__file__), TASK / "prototype/multi_user_selection.py",
              TASK / "prototype/test_multi_user.py", OLD / "delivery_manifest.json",
              OLD / "evidence/selection_extended/manifest.json",
              OLD / "evidence/selection_extended/search_trials.json",
              OLD / "evidence/selection_extended/candidate_sets.json",
              prior.POOL / "manifest.json", prior.POOL / "meter_curves_train.npz",
              prior.POOL / "meter_sources.csv", source.SPLIT]
    source.write_json(OUTPUT / "manifest.json", {
        "status": "REVISED_SELECTION_PENDING_VERIFICATION", "level": "R2",
        "anchor_date": anchor, "retained_dates": sorted(matrices),
        "allowed_train_dates": dates, "source_count": len(frozen), "load_bus_count": len(bus_counts),
        "minimum_sources": 32, "maximum_sources_in_model": None,
        "multi_user_bus_supported": True, "actual_multi_user_bus_count":
        sum(count > 1 for count in bus_counts.values()),
        "actual_multiple_sources_possible_with_full_coverage_in_this_pool": False,
        "count_bound_scope": "Qualified train pool; distinct users; peak below 3.90075 MW",
        "rescaled": False, "source_duplicated": False, "synthetic_background": False,
        "mapping_rule": "Lexicographic source ID, round-robin assignment to zero-based load buses 1..32",
        "unit_status": "unit_basis_ruling", "reactive_power_generated": False,
        "market_clearing_modified": False, "date_coverage_global_optimum": False,
        "inputs": {str(p.relative_to(ROOT)): source.digest(p) for p in inputs},
        "outputs": {p.name: source.digest(p) for p in OUTPUT.iterdir() if p.is_file()},
    })
    print(json.dumps({"new_solver_result": info, "selected_anchor": anchor,
                      "source_count": len(frozen), "retained_dates": sorted(matrices),
                      "actual_multi_user_bus_count": sum(c > 1 for c in bus_counts.values()),
                      "maximum_count_bound": max(r["maximum_distinct_sources_or_upper_bound"]
                                                 for r in bound_rows)}), flush=True)


if __name__ == "__main__":
    main()
