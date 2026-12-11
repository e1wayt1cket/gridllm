"""Archive bounded train-only searches and a fixed real-meter bus mapping."""

from __future__ import annotations

import collections
import csv
import json
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

import select_real_loads as source

ROOT = source.ROOT
POOL = source.OUT / "source_pool"
OUTPUT = source.OUT / "selection"
SECONDS = 20


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def assert_inputs():
    manifest = json.loads((POOL / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["inputs"].items():
        if source.digest(ROOT / name) != expected:
            raise ValueError(f"Changed extraction input: {name}")
    for name, expected in manifest["outputs"].items():
        if source.digest(POOL / name) != expected:
            raise ValueError(f"Changed extracted output: {name}")


def solve_selection(curves, users, *, count=None, target=source.TARGET,
                    lower=source.LOWER, upper=source.UPPER, seconds=SECONDS):
    """Use integer membership only in offline data selection, never dispatch."""
    periods, n = curves.shape
    groups = sorted(set(users))
    group_rows = np.array([[float(u == group) for u in users] for group in groups])
    if count is None:
        matrix = np.vstack([curves, group_rows])
        constraint = LinearConstraint(csr_matrix(matrix), -np.inf,
                                      np.r_[np.full(periods, upper), np.ones(len(groups))])
        objective = -np.ones(n)
        bounds = Bounds(np.zeros(n), np.ones(n))
        integrality = np.ones(n)
    else:
        # A peak witness prevents an epigraph from pretending a low-load day
        # attained the target. The bound is valid because every load is nonnegative.
        size = n + periods + 2
        peak_index, error_index = size - 2, size - 1
        matrix, lo, hi = [], [], []

        def add(row, a=-np.inf, b=np.inf):
            matrix.append(row)
            lo.append(a)
            hi.append(b)

        row = np.zeros(size)
        row[:n] = 1
        add(row, count, count)
        for group in group_rows:
            row = np.zeros(size)
            row[:n] = group
            add(row, b=1)
        row = np.zeros(size)
        row[n:n + periods] = 1
        add(row, 1, 1)
        for period in range(periods):
            row = np.zeros(size)
            row[:n] = curves[period]
            row[peak_index] = -1
            add(row, b=0)
            row = -row
            row[n + period] = upper
            add(row, b=upper)
        row = np.zeros(size)
        row[peak_index], row[error_index] = 1, -1
        add(row, b=target)
        row = np.zeros(size)
        row[peak_index], row[error_index] = -1, -1
        add(row, b=-target)
        low_bounds = np.zeros(size)
        low_bounds[peak_index] = lower
        high_bounds = np.r_[np.ones(n + periods), upper, np.inf]
        bounds = Bounds(low_bounds, high_bounds)
        integrality = np.r_[np.ones(n + periods), 0, 0]
        objective = np.zeros(size)
        objective[error_index] = 1
        constraint = LinearConstraint(csr_matrix(np.array(matrix)), lo, hi)
    started = time.monotonic()
    result = milp(objective, integrality=integrality, bounds=bounds,
                  constraints=constraint,
                  options={"time_limit": seconds, "mip_rel_gap": 0.0})
    selected = None
    if result.x is not None:
        selected = np.flatnonzero(result.x[:n] > 0.5)
        actual_peak = float(curves[:, selected].sum(axis=1).max())
        unique = len({users[i] for i in selected}) == len(selected)
        valid = unique and actual_peak <= upper + 1e-8
        if count is not None:
            valid &= len(selected) == count and actual_peak >= lower - 1e-8
        if not valid:
            raise ValueError("Solver incumbent failed direct feasibility checks")
    info = {
        "status": int(result.status), "message": str(result.message),
        "time_limit_seconds": seconds, "elapsed_seconds": time.monotonic() - started,
        "proved_optimal": result.status == 0, "selected_count":
        None if selected is None else len(selected),
        "peak_mw": None if selected is None else actual_peak,
    }
    for name in ["fun", "mip_dual_bound", "mip_gap", "mip_node_count"]:
        value = getattr(result, name, None)
        info[name] = None if value is None else float(value)
    return selected, info


def whole_user_inventory(dates):
    """Materialize only complete authorized user-days from the historical pool."""
    coverage_path = ROOT / "reports/v2_user_date_coverage.csv"
    curves_path = ROOT / "data/processed/v2/v2_user_day_curves.npz"
    available = collections.defaultdict(dict)
    with np.load(curves_path, allow_pickle=False) as archive:
        for row in read_csv(coverage_path):
            date = row["date"]
            if date not in dates:
                continue
            if row["all_meters_complete"] != "True":
                continue
            source.require_train(date, dates)
            key = f"{date}|{row['user_id']}"
            if key not in archive.files:
                continue
            curve = archive[key]
            if (curve.shape == (96,) and np.isfinite(curve).all()
                    and curve.min() >= 0 and 0 < curve.max() <= source.UPPER):
                available[date][row["user_id"]] = curve
    common = set.intersection(*(set(available[d]) for d in sorted(dates)))
    rows = [{"date": date, "eligible_complete_users": len(available[date]),
             "fixed_user_pool_count": len(common),
             "fixed_pool_all_sources_peak_mw": float(
                 np.array([available[date][u] for u in sorted(common)]).sum(axis=0).max())}
            for date in sorted(dates)]
    return rows, {str(p.relative_to(ROOT)): source.digest(p)
                  for p in [coverage_path, curves_path]}


def main():
    assert_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    dates = source.allowed_dates()
    whole_rows, extra_inputs = whole_user_inventory(set(dates))
    source.write_csv(OUTPUT / "whole_user_inventory.csv", whole_rows)
    rows = read_csv(POOL / "meter_sources.csv")
    by_date = collections.defaultdict(dict)
    for row in rows:
        source.require_train(row["date"], set(dates))
        if 0 < float(row["peak_mw"]) <= source.UPPER:
            by_date[row["date"]][row["source_id"]] = row
    common = set.intersection(*(set(by_date[d]) for d in dates))
    common_users = {by_date[dates[0]][key]["user_id"] for key in common}
    if (min(r["eligible_complete_users"] for r in whole_rows) >= 32
            or len(common_users) >= 32):
        raise ValueError("The full-date feasibility premise changed; review before R2")
    trials = []
    frozen = None
    with np.load(POOL / "meter_curves_train.npz", allow_pickle=False) as archive:
        for date in dates:
            candidates = sorted(by_date[date])
            users = [by_date[date][key]["user_id"] for key in candidates]
            if len(set(users)) < 32:
                trials.append({"date": date, "stage": "R2_count_bound",
                               "eligible_distinct_users": len(set(users)),
                               "proved_infeasible_32": True})
                continue
            source.require_train(date, set(dates))
            curves = np.column_stack([archive[f"{date}|{key}"] for key in candidates])
            selected, info = solve_selection(curves, users)
            info.update(date=date, stage="R2_maximum_coverage")
            trials.append(info)
            source.write_json(OUTPUT / "search_trials.json", trials)
            print(json.dumps(info), flush=True)
            if info["proved_optimal"] and info["selected_count"] < 32:
                continue
            selected, info = solve_selection(curves, users, count=32)
            info.update(date=date, stage="R2_peak_match")
            trials.append(info)
            source.write_json(OUTPUT / "search_trials.json", trials)
            print(json.dumps(info), flush=True)
            if selected is not None:
                frozen = sorted(candidates[i] for i in selected)
                anchor = date
                break
        if frozen is None:
            raise RuntimeError("R2 budget exhausted without a feasible incumbent; do not infer infeasibility")
        mapping = [{"source_id": key, "user_id": by_date[anchor][key]["user_id"],
                    "industry": by_date[anchor][key]["industry"],
                    "bus_zero_based": bus, "bus_one_based": bus + 1,
                    "source_kind": "individual_meter"}
                   for bus, key in enumerate(frozen, start=1)]
        source.write_csv(OUTPUT / "source_bus_mapping.csv", mapping)
        day_rows, matrices, retained_metadata = [], {}, []
        all_metadata = {(r["date"], r["source_id"]): r for r in rows}
        for date in dates:
            missing = [key for key in frozen if (date, key) not in all_metadata]
            row = {"date": date, "missing_sources": ";".join(missing),
                   "peak_mw": "", "peak_error_mw": "", "energy_mwh": "",
                   "covered_load_buses": "", "retained": False, "reason": "missing_sources"}
            if not missing:
                source.require_train(date, set(dates))
                matrix = np.zeros((96, 33))
                for item in mapping:
                    matrix[:, item["bus_zero_based"]] = archive[f"{date}|{item['source_id']}"]
                total = matrix.sum(axis=1)
                peak = float(total.max())
                keep = source.LOWER <= peak <= source.UPPER
                row.update(peak_mw=peak, peak_error_mw=peak - source.TARGET,
                           energy_mwh=float(total.sum() * .25),
                           covered_load_buses=int((matrix.sum(axis=0) > 0).sum()),
                           retained=keep, reason="PASS" if keep else "peak_outside_frozen_range")
                if keep:
                    matrices[date] = matrix
                    retained_metadata.extend(all_metadata[(date, key)] for key in frozen)
            day_rows.append(row)
        source.write_csv(OUTPUT / "date_coverage.csv", day_rows)
        source.write_csv(OUTPUT / "selected_meter_days.csv", retained_metadata)
        np.savez_compressed(OUTPUT / "bus_active_load_mw.npz", **matrices)
    source.write_json(OUTPUT / "search_trials.json", trials)
    source.write_json(OUTPUT / "manifest.json", {
        "status": "SELECTED_PENDING_INDEPENDENT_VERIFICATION", "level": "R2",
        "anchor_date": anchor, "source_count": len(frozen), "covered_load_buses": 32,
        "allowed_train_dates": dates, "retained_dates": sorted(matrices),
        "target_mw": source.TARGET, "lower_mw": source.LOWER, "upper_mw": source.UPPER,
        "mapping_rule": "Lexicographic meter ID to zero-based bus 1 through 32",
        "selection_rule": "Chronological first feasible day; minimize peak error on that day",
        "r0_fixed_user_pool_count": whole_rows[0]["fixed_user_pool_count"],
        "r1_common_meter_count": len(common), "r1_common_distinct_user_count": len(common_users),
        "scope_of_infeasibility": "Inventoried pools; one selected meter per user",
        "all_dates_globally_searched": False, "date_coverage_maximized": False,
        "single_day_global_optimum": trials[-1]["proved_optimal"],
        "scipy": scipy.__version__, "solver": "scipy.optimize.milp / bundled HiGHS",
        "load_unit": "MW", "dt_hours": .25, "unit_status": source.il.unit_status(),
        "real_reactive_power_available": False, "reactive_power_generated": False,
        "non_train_sample_arrays_materialized": False,
        "inputs": {**extra_inputs, **{str(p.relative_to(ROOT)): source.digest(p) for p in
                   [POOL / "manifest.json", POOL / "meter_sources.csv",
                    POOL / "meter_curves_train.npz", Path(__file__),
                    Path(source.__file__), OUTPUT.parent.parent / "EXECUTION_SPEC.md"]}},
        "outputs": {p.name: source.digest(p) for p in OUTPUT.iterdir() if p.is_file()},
    })
    print(json.dumps({"anchor_date": anchor, "retained_dates": sorted(matrices),
                      "source_count": len(frozen)}), flush=True)


if __name__ == "__main__":
    main()
