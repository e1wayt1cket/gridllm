"""One-dimensional discharge-ask scan on the v8 settlement.

Only the discharge ask moves. Charge ask, charge quantity, discharge quantity
and the other three units' quotes are the 400-CNY control arm's values, which
M5-C measured: `[0.0, 0.4, theta, 0.4]` on one unit, truthful elsewhere.

The grid is the brief's: 50-CNY steps to 300, 25-CNY steps to 700, and the band
edges 900, 1200, 1499, 1500. The grid's best level is reported as the best
grid level, never as a continuous optimum.

Read-only with respect to every frozen artifact. Writes only the JSON named.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import m5c_objective as objective

DATES = ("2021-10-18", "2021-12-04", "2021-12-14")
CONTROL_QUOTE = (0.0, 0.4, 400.0, 0.4)


def levels():
    """The declared grid, as a sorted tuple of distinct levels."""
    grid = [*range(0, 301, 50), *range(325, 501, 25), *range(525, 701, 25),
            900, 1200, 1499, 1500]
    return tuple(sorted(set(float(v) for v in grid)))


def scan_quote(theta):
    """The 400 control with its discharge ask replaced by `theta`."""
    return [CONTROL_QUOTE[0], CONTROL_QUOTE[1], float(theta), CONTROL_QUOTE[3]]


def _day_task(args):
    date, unit, theta, low, high = args
    quote = scan_quote(theta)
    record = objective.day_record(date, unit, np.asarray(quote, float), low, high)
    record["theta"] = float(theta)
    return record


def points_for(unit, records, theta):
    return sorted((r for r in records if r["unit"] == unit and r["theta"] == theta),
                  key=lambda r: r["day"])


def summarize(records, benchmark, dates=DATES, grid=None):
    """Per unit and day: every level, the best level, and the two anchors."""
    grid = tuple(float(v) for v in (levels() if grid is None else grid))
    out = {"units": {}, "levels": list(grid)}
    for unit in sorted({r["unit"] for r in records}):
        unit_records = [r for r in records if r["unit"] == unit]
        days = {}
        for date in dates:
            rows = sorted((r for r in unit_records if r["day"] == date),
                          key=lambda r: r["theta"])
            cleared = [r for r in rows if r["status"] == "cleared"]
            best = max(cleared, key=lambda r: r["payoff_cny"]) if cleared else None
            truthful = next((r for r in rows if r["theta"] == 0.0), None)
            control = next((r for r in rows if r["theta"] == 400.0), None)
            days[date] = {
                "points": [compact(r, truthful, benchmark, unit, date) for r in rows],
                "best": compact(best, truthful, benchmark, unit, date) if best else None,
                "truthful": compact(truthful, truthful, benchmark, unit, date) if truthful else None,
                "control_400": compact(control, truthful, benchmark, unit, date) if control else None,
                "failures": [r.get("failure") for r in rows if r["status"] != "cleared"],
            }
        means = []
        for theta in grid:
            rows = points_for(unit, unit_records, theta)
            cleared = [r for r in rows if r["status"] == "cleared"]
            values = [r["payoff_cny"] for r in cleared]
            # `value` ranks only a level that cleared every day; the
            # cleared-only mean is reported beside it so a failed day does not
            # hide the curve.
            means.append({
                "theta": theta,
                "value": float(np.mean(values))
                if len(cleared) == len(rows) else None,
                "value_cleared_only": float(np.mean(values)) if values else None,
                "cleared_days": len(cleared),
            })
        comparable = [m for m in means if m["value"] is not None]
        best_mean = max(comparable, key=lambda m: m["value"]) if comparable else None
        truthful_mean = next((m["value"] for m in means if m["theta"] == 0.0), None)
        control_mean = next((m["value"] for m in means if m["theta"] == 400.0), None)
        out["units"][unit] = {
            "days": days,
            "mean_curve": means,
            "best_mean_level": best_mean,
            "truthful_mean": truthful_mean,
            "control_400_mean": control_mean,
        }
    return out


def compact(record, truthful, benchmark, unit, date):
    """One table row; `None` where the day did not clear."""
    if record is None:
        return None
    row = {"theta": record["theta"], "status": record["status"]}
    if record["status"] != "cleared":
        row["failure"] = record.get("failure")
        return row
    row.update(payoff_cny=record["payoff_cny"],
               charge_mwh=record["traded_mwh"]["charge"],
               discharge_mwh=record["traded_mwh"]["discharge"],
               declared_mwh=record["declared_mwh"],
               fill_rate=record["fill_rate"],
               soc_start=record["soc_start"], soc_end=record["soc_end"],
               degradation_cny=record["degradation_cny"],
               gap_blocks=record["gap_blocks"])
    if truthful is not None and truthful["status"] == "cleared":
        row["delta_vs_truthful_cny"] = record["payoff_cny"] - truthful["payoff_cny"]
    upper = benchmark.get(unit, {}).get(date, {}).get("offline_upper_bound_cny")
    if upper is not None:
        row["gap_to_upper_bound_cny"] = upper - record["payoff_cny"]
    return row


def load_benchmark(path):
    """`{unit: {day: record}}` from the M5-C benchmark, if it is on disk."""
    source = Path(path)
    if not source.exists():
        return {}
    payload = json.loads(source.read_text(encoding="utf-8"))
    out = {}
    for day in payload.get("records", []):
        for unit, record in day.get("units", {}).items():
            out.setdefault(unit, {})[day["day"]] = record
    return out


def run(out_path, workers, benchmark_path, dates=DATES,
        units=("ESS17", "ESS9"), grid=None):
    low, high = objective.quote_bounds("ESS17")
    grid = tuple(float(v) for v in (levels() if grid is None else grid))
    tasks = [(date, unit, theta, low, high)
             for unit in units for theta in grid for date in dates]
    with Pool(workers) as pool:
        records = pool.map(_day_task, tasks)
    benchmark = load_benchmark(benchmark_path)
    payload = {"dates": list(dates), "control_quote": list(CONTROL_QUOTE),
               "workers": workers, "records": records,
               "summary": summarize(records, benchmark, dates, grid)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c2/scan.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--benchmark", default="tmp/m5c/benchmark.json")
    parser.add_argument("--dates", default=",".join(DATES),
                        help="comma-separated load dates")
    parser.add_argument("--units", default="ESS17,ESS9")
    parser.add_argument("--levels", default=None,
                        help="comma-separated discharge asks; default is the grid")
    args = parser.parse_args(argv)
    grid = (None if args.levels is None
            else tuple(float(v) for v in args.levels.split(",") if v.strip()))
    payload = run(args.out, args.workers, args.benchmark,
                  tuple(d for d in args.dates.split(",") if d),
                  tuple(u for u in args.units.split(",") if u), grid)
    def shown(value):
        return None if value is None else round(value, 1)

    for unit, summary in payload["summary"]["units"].items():
        print(unit, "best mean", summary["best_mean_level"],
              "truthful", shown(summary["truthful_mean"]),
              "control400", shown(summary["control_400_mean"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
