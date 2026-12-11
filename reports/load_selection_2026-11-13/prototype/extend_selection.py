"""Compare fixed-source date coverage among bounded train-only candidates."""

import collections
import json
from pathlib import Path

import numpy as np

import search_loads as search
import select_real_loads as source

OUTPUT = source.OUT / "selection_extended"


def evaluate(ids, dates, metadata, curves):
    metrics, matrices = [], {}
    for date in dates:
        source.require_train(date, set(dates))
        missing = [key for key in ids if (date, key) not in metadata]
        row = {"date": date, "missing_sources": ";".join(missing),
               "peak_mw": "", "peak_error_mw": "", "energy_mwh": "",
               "covered_load_buses": "", "retained": False, "reason": "missing_sources"}
        if not missing:
            matrix = np.zeros((96, 33))
            for bus, key in enumerate(ids, start=1):
                matrix[:, bus] = curves[f"{date}|{key}"]
            total = matrix.sum(axis=1)
            peak = float(total.max())
            keep = source.LOWER <= peak <= source.UPPER
            row.update(peak_mw=peak, peak_error_mw=peak - source.TARGET,
                       energy_mwh=float(total.sum() * .25),
                       covered_load_buses=int((matrix.sum(axis=0) > 0).sum()),
                       retained=keep, reason="PASS" if keep else "peak_outside_frozen_range")
            if keep:
                matrices[date] = matrix
        metrics.append(row)
    return metrics, matrices


def main():
    search.assert_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    dates = source.allowed_dates()
    allowed = set(dates)
    rows = search.read_csv(search.POOL / "meter_sources.csv")
    metadata = {(r["date"], r["source_id"]): r for r in rows}
    curves = {}
    with np.load(search.POOL / "meter_curves_train.npz", allow_pickle=False) as archive:
        for key in archive.files:
            source.require_train(key.split("|")[0], allowed)
            curves[key] = archive[key]
    by_date = collections.defaultdict(dict)
    for row in rows:
        if 0 < float(row["peak_mw"]) <= source.UPPER:
            by_date[row["date"]][row["source_id"]] = row
    trials, candidates = [], []
    for date in dates:
        ids = sorted(by_date[date])
        users = [by_date[date][key]["user_id"] for key in ids]
        if len(set(users)) < 32:
            trials.append({"date": date, "stage": "count_bound",
                           "distinct_users": len(set(users)), "proved_infeasible_32": True})
            continue
        matrix = np.column_stack([curves[f"{date}|{key}"] for key in ids])
        chosen, bound = search.solve_selection(matrix, users)
        bound.update(date=date, stage="maximum_coverage")
        trials.append(bound)
        if bound["proved_optimal"] and bound["selected_count"] < 32:
            continue
        chosen, match = search.solve_selection(matrix, users, count=32)
        match.update(date=date, stage="peak_match")
        trials.append(match)
        if chosen is not None:
            frozen = sorted(ids[i] for i in chosen)
            metrics, retained = evaluate(frozen, dates, metadata, curves)
            candidates.append({"anchor_date": date, "source_ids": frozen,
                               "anchor_peak_mw": match["peak_mw"],
                               "anchor_peak_error_mw": abs(match["peak_mw"] - source.TARGET),
                               "anchor_peak_optimal": match["proved_optimal"],
                               "retained_dates": sorted(retained),
                               "retained_day_count": len(retained)})
            print(json.dumps(candidates[-1]), flush=True)
        source.write_json(OUTPUT / "search_trials.json", trials)
        source.write_json(OUTPUT / "candidate_sets.json", candidates)
    if not candidates:
        raise RuntimeError("No feasible candidate found within budget")
    best = min(candidates, key=lambda c: (-c["retained_day_count"],
               c["anchor_peak_error_mw"], c["source_ids"], c["anchor_date"]))
    ids, anchor = best["source_ids"], best["anchor_date"]
    metrics, matrices = evaluate(ids, dates, metadata, curves)
    mapping = [{"source_id": key, "user_id": metadata[(anchor, key)]["user_id"],
                "industry": metadata[(anchor, key)]["industry"],
                "bus_zero_based": bus, "bus_one_based": bus + 1,
                "source_kind": "individual_meter"}
               for bus, key in enumerate(ids, start=1)]
    source.write_csv(OUTPUT / "source_bus_mapping.csv", mapping)
    source.write_csv(OUTPUT / "date_coverage.csv", metrics)
    source.write_csv(OUTPUT / "selected_meter_days.csv",
                     [metadata[(date, key)] for date in sorted(matrices) for key in ids])
    np.savez_compressed(OUTPUT / "bus_active_load_mw.npz", **matrices)
    source.write_json(OUTPUT / "search_trials.json", trials)
    source.write_json(OUTPUT / "candidate_sets.json", candidates)
    first = json.loads((search.OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    inputs = [Path(__file__), Path(search.__file__), Path(source.__file__),
              OUTPUT.parent.parent / "EXTENDED_SEARCH_SPEC.md", search.POOL / "manifest.json",
              search.POOL / "meter_curves_train.npz", search.POOL / "meter_sources.csv",
              search.OUTPUT / "manifest.json", source.SPLIT]
    source.write_json(OUTPUT / "manifest.json", {
        "status": "SELECTED_PENDING_INDEPENDENT_VERIFICATION", "level": "R2",
        "anchor_date": anchor, "source_count": len(ids), "covered_load_buses": 32,
        "allowed_train_dates": dates, "retained_dates": sorted(matrices),
        "source_ids": ids, "target_mw": source.TARGET,
        "lower_mw": source.LOWER, "upper_mw": source.UPPER,
        "mapping_rule": "Lexicographic meter ID to zero-based bus 1 through 32",
        "selection_rule": "Most retained dates among generated candidates, then smallest anchor peak error",
        "generated_candidate_count": len(candidates), "date_coverage_global_optimum": False,
        "single_day_peak_optimum_for_selected_anchor": best["anchor_peak_optimal"],
        "r0_fixed_user_pool_count": first["r0_fixed_user_pool_count"],
        "r1_common_meter_count": first["r1_common_meter_count"],
        "r1_common_distinct_user_count": first["r1_common_distinct_user_count"],
        "scope_of_infeasibility": first["scope_of_infeasibility"],
        "unit_status": first["unit_status"], "load_unit": "MW", "dt_hours": .25,
        "rescaled": False, "zero_imputation": False,
        "real_reactive_power_available": False, "reactive_power_generated": False,
        "non_train_sample_arrays_materialized": False,
        "solver": first["solver"], "scipy": first["scipy"],
        "inputs": {str(p.relative_to(source.ROOT)): source.digest(p) for p in inputs},
        "outputs": {p.name: source.digest(p) for p in OUTPUT.iterdir() if p.is_file()},
    })
    print(json.dumps({"selected": best}), flush=True)


if __name__ == "__main__":
    main()
