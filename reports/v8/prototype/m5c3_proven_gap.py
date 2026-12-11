"""Re-clear the 475 peak with the MIP gap proved.

M5-C2's 25-CNY scan ranks asks at the protocol's 1% gap, where 19-24 of a day's
24 blocks are gap-certified rather than proved. The 475-versus-400 margin
(+9.3 CNY/day for ESS17, +7.4 for ESS9) is the same order as the drift a
proven re-clear produced on the truthful arm, so the peak is re-cleared here at
`gap_tolerance=0.0` (Gurobi `MIPGap = 1e-6`) before it is reported as an
improvement over 400.

Arms are the truthful vector, the 400 control and one or more candidate asks
(`--thetas`, the scan peak 475 by default); `--dates` defaults to the scan's
three days and `--units` to both units; the one-dimensional family is the
scan's. Each record counts the
blocks the model certified OPTIMAL and the blocks it certified through the
pinned clearing's absolute tolerance (`MIPGapAbs = 0.001`), which binds on a
window whose objective is near zero; the achieved relative gap is recorded so
neither is hidden.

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
#: The two reference arms; the third is the candidate ask named on the command
#: line (`--theta`, the scan peak by default).
REFERENCE_ARMS = {"truthful": 0.0, "control_400": 400.0}


def arms_for(thetas):
    """The reference arms plus one candidate arm per ask."""
    return {**REFERENCE_ARMS, **{f"ask_{t:g}": float(t) for t in thetas}}

#: Worker-local record of each window's certification, filled by `enable_proven`.
BLOCKS = []


def enable_proven():
    """Make `m2_window_replica.clear_window` solve to a proved gap.

    The replica resolves `clear_window` through its own module global, so
    replacing the attribute reaches `measure_m5a.walk`; each pool worker must
    call this itself because Windows spawns fresh interpreters.
    """
    import m2_window_replica as replica
    if not hasattr(replica, "_m5c3_clear"):
        original = replica.clear_window

        def proven(day, *, seconds=300.0, gap_tolerance=0.0, **_):
            out, dispatch, pricing = original(day, seconds=seconds,
                                              gap_tolerance=0.0)
            BLOCKS.append({
                "gap_solved": bool(out["gap_solved"]),
                "optimal": bool(dispatch is not None and dispatch["optimal"]),
                "achieved_gap": (None if dispatch is None
                                 else float(dispatch.get("optimality_gap", 0.0))),
                "failure": out["failure"]})
            return out, dispatch, pricing

        replica.clear_window = proven
        replica._m5c3_clear = original


def arm_quote(theta):
    """The scan family: only the discharge ask moves."""
    return np.array([0.0, 0.4, float(theta), 0.4])


def _day_task(args):
    enable_proven()
    date, unit, arm_name, theta, low, high = args
    BLOCKS.clear()
    record = objective.day_record(date, unit, arm_quote(theta), low, high)
    record["arm"] = arm_name
    record.update(
        blocks_total=len(BLOCKS),
        blocks_optimal=sum(1 for block in BLOCKS if block["optimal"]),
        absolute_gap_blocks=sum(1 for block in BLOCKS
                                if block["optimal"] and block["gap_solved"]),
        max_achieved_gap=max((block["achieved_gap"] or 0.0 for block in BLOCKS),
                             default=0.0))
    return record


def summarize(records, arm_names=None, dates=None):
    """Per unit: per-day values, day means, and the deltas to the two
    reference arms. `arm_names` is the declared order; records alone suffice.
    `dates` defaults to the M5-C set; `--dates` overrides it."""
    dates = dates or DATES
    arm_names = arm_names or sorted({r["arm"] for r in records})
    out = {"arms": arm_names, "units": {}}
    for unit in sorted({r["unit"] for r in records}):
        rows = [r for r in records if r["unit"] == unit]
        per_day = {date: {} for date in dates}
        for date in dates:
            for arm in arm_names:
                row = next((r for r in rows
                            if r["day"] == date and r["arm"] == arm), None)
                per_day[date][arm] = (
                    row["payoff_cny"] if row and row["status"] == "cleared" else None)
        means = {}
        for arm in arm_names:
            values = [per_day[date][arm] for date in dates]
            means[arm] = (float(np.mean(values)) if all(v is not None for v in values)
                          else None)

        def delta(base):
            if means[base] is None:
                return {}
            return {arm: means[arm] - means[base] for arm in arm_names
                    if arm != base and means[arm] is not None}

        cleared = [r for r in rows if r["status"] == "cleared"]
        # A proven comparison needs every cleared day's 24 windows solved to the
        # model's own optimum; the absolute-gap windows are reported beside it.
        proven = (len(cleared) == len(rows) == len(dates) * len(arm_names)
                  and all(r.get("blocks_total") == 24
                          and r.get("blocks_optimal") == 24 for r in cleared))
        out["units"][unit] = {
            "per_day": per_day,
            "mean": means,
            "delta_vs_truthful": delta("truthful"),
            "delta_vs_400": delta("control_400"),
            "all_days_cleared": all(v is not None for date in dates
                                    for v in per_day[date].values()),
            "failures": [r.get("failure") for r in rows if r["status"] != "cleared"],
            "absolute_gap_blocks": sum(r.get("absolute_gap_blocks", 0)
                                       for r in cleared),
            "max_achieved_gap": max((r.get("max_achieved_gap", 0.0) for r in cleared),
                                    default=0.0),
            "proven": proven,
        }
    return out


def run(out_path, workers, thetas, units, dates=None):
    dates = dates or DATES
    low, high = objective.quote_bounds("ESS17")
    arm_map = arms_for(thetas)
    tasks = [(date, unit, arm, theta, low, high)
             for unit in units for arm, theta in arm_map.items()
             for date in dates]
    records = []
    with Pool(workers) as pool:
        for record in pool.imap_unordered(_day_task, tasks):
            records.append(record)
            print(record["day"], record["unit"], record["arm"], record["status"],
                  record.get("payoff_cny"),
                  f"optimal {record.get('blocks_optimal')}/{record.get('blocks_total')}",
                  "abs-gap", record.get("absolute_gap_blocks"),
                  "max-gap", record.get("max_achieved_gap"), flush=True)
    records.sort(key=lambda r: (r["unit"], r["day"], r["arm"]))
    payload = {"dates": list(dates), "records": records,
               "summary": summarize(records, list(arm_map), dates)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c3/proven_gap.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--thetas", default="475",
                        help="candidate discharge asks, comma separated")
    parser.add_argument("--units", default="ESS17,ESS9")
    parser.add_argument("--dates", default=",".join(DATES),
                        help="days to clear, comma separated")
    args = parser.parse_args(argv)
    thetas = [float(t) for t in args.thetas.split(",") if t.strip()]
    units = [u for u in args.units.split(",") if u.strip()]
    dates = [d.strip() for d in args.dates.split(",") if d.strip()]
    payload = run(args.out, args.workers, thetas, units, dates)
    for unit, summary in payload["summary"]["units"].items():
        print(unit, "mean", {k: (None if v is None else round(v, 2))
                             for k, v in summary["mean"].items()},
              "vs400", {k: round(v, 2)
                        for k, v in summary["delta_vs_400"].items()
                        if not k.startswith("control") and k != "truthful"},
              "proven", summary["proven"],
              "abs-gap windows", summary["absolute_gap_blocks"],
              "worst achieved gap", f"{summary['max_achieved_gap']:.1e}",
              flush=True)
    if not all(s["proven"] and s["all_days_cleared"]
               for s in payload["summary"]["units"].values()):
        print("NOT a proved comparison: see the per-record counts above.",
              flush=True)
        return 1
    if any(s["absolute_gap_blocks"] for s in payload["summary"]["units"].values()):
        print("Note: those windows were certified through the pinned model's "
              "absolute tolerance, not a relative 1e-6 gap.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
