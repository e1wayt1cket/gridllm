"""M11 Phase B: Truthful against the fixed-375 quote on the same sample days.

Both arms replay the fourteen certified days through the real rolling-window
environment with the quote held constant, as the M10 replay does, and are
scored by the V8 settlement: `new_reward_cny` is the fleet day payoff
`economic_payoff_cny`, cash and terminal inventory stay separate columns.
Nothing trains, selects or qualifies a policy.

The truthful arm is the same `m10_replay.run_day` call that produced
`M11_replay.csv`; `--import-truthful` copies those rows instead of re-running
them. The fixed-375 arm is `eval_direct_pairs.FIXED_375` over the same dates.

Resume is per (arm, day): a day already carrying a FLEET row is skipped, and
the CSV and summary are rewritten after every day.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import grid  # noqa: F401  ortools must load before pandas on this platform

import m10_replay
from eval_direct_pairs import FIXED_375
from local_da_days import load_pair
from rl_da_env import E_MAX_MWH, storage_agents

TRUTHFUL = m10_replay.TRUTHFUL
ARMS = {"truthful": TRUTHFUL, "fixed_375": FIXED_375}
OUT_CSV = ROOT / "reports/v8/M11_baseline_comparison.csv"
OUT_JSON = ROOT / "reports/v8/M11_baseline_summary.json"
TRUTHFUL_SOURCE = ROOT / "reports/v8/M11_replay.csv"
FIELDS = m10_replay.FIELDS
MONEY = ("raw_lmp_payoff_cny", "settlement_cash_cny", "degradation_cny",
         "terminal_inventory_cny", "new_reward_cny")


def load_rows():
    if not OUT_CSV.exists():
        return []
    with OUT_CSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def import_truthful(rows):
    """Copy the M11 replay day rows under the truthful arm label."""
    done = {(r["case"], r["load_date"]) for r in rows if r["unit"] == "FLEET"}
    if any(case == "truthful" for case, _ in done):
        return rows
    if not TRUTHFUL_SOURCE.exists():
        return rows
    with TRUTHFUL_SOURCE.open(encoding="utf-8", newline="") as handle:
        source = [r for r in csv.DictReader(handle) if r["case"] == "day"]
    for row in source:
        if ("truthful", row["load_date"]) in done:
            continue
        row["case"] = "truthful"
        rows.append(row)
    return rows


def completed(rows):
    return {(r["case"], r["load_date"]) for r in rows
            if r["unit"] == "FLEET" and r["status"] in ("cleared", "aborted")}


def run_arm(arm, date, seconds):
    pair = load_pair(date)
    rows = m10_replay.run_day(pair, seconds, quote=ARMS[arm])
    for row in rows:
        row["case"] = arm
    return rows


def write(rows, sample):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps(summarize(rows, sample), indent=2),
                        encoding="utf-8")


def _stats(values):
    values = [float(v) for v in values]
    if not values:
        return None
    return {"n": len(values), "mean": float(np.mean(values)),
            "median": float(np.median(values)), "min": float(np.min(values)),
            "max": float(np.max(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def summarize(rows, sample):
    dates = [entry["load_date"] for entry in sample]
    fleet = {(r["case"], r["load_date"]): r for r in rows
             if r["unit"] == "FLEET"}
    units = {(r["case"], r["load_date"], r["unit"]): r for r in rows
             if r["unit"] != "FLEET"}

    def arm_summary(arm):
        cleared = [fleet[(arm, d)] for d in dates
                   if fleet.get((arm, d), {}).get("status") == "cleared"]
        aborted = [fleet[(arm, d)] for d in dates
                   if fleet.get((arm, d), {}).get("status") == "aborted"]
        failed = [{"load_date": d, "failure": fleet[(arm, d)]["failure"]}
                  for d in dates
                  if fleet.get((arm, d), {}).get("status") == "aborted"]
        unit_values = {u.name: [] for u in storage_agents()}
        cycles = []
        for day_row in cleared:
            for unit in unit_values:
                key = (arm, day_row["load_date"], unit)
                if key in units and units[key]["new_reward_cny"] not in (None, ""):
                    unit_values[unit].append(
                        float(units[key]["new_reward_cny"]))
            discharges = [float(units[(arm, day_row["load_date"], u.name)]["discharge_mwh"])
                          for u in storage_agents()
                          if (arm, day_row["load_date"], u.name) in units]
            if discharges:
                cycles.append(sum(discharges) / (len(discharges) * E_MAX_MWH))
        return {
            "days_cleared": len(cleared),
            "days_aborted": len(aborted),
            "failures": failed,
            "fleet": {field: _stats([r[field] for r in cleared])
                      for field in MONEY},
            "per_unit_reward_cny": {name: _stats(v)
                                    for name, v in unit_values.items()},
            "charge_mwh_total": float(sum(
                float(r["charge_mwh"]) for r in cleared)),
            "discharge_mwh_total": float(sum(
                float(r["discharge_mwh"]) for r in cleared)),
            "equivalent_cycles_per_unit": _stats(cycles) if cycles else None,
            "scarcity_days": sorted(
                r["load_date"] for r in cleared
                if r["raw_lmp_max"] not in (None, "")
                and float(r["raw_lmp_max"]) >= 1000.0),
        }

    paired = [d for d in dates
              if fleet.get(("truthful", d), {}).get("status") == "cleared"
              and fleet.get(("fixed_375", d), {}).get("status") == "cleared"]
    delta = {d: float(fleet[("fixed_375", d)]["new_reward_cny"])
             - float(fleet[("truthful", d)]["new_reward_cny"]) for d in paired}
    delta_stats = _stats(delta.values())
    worst = min(delta, key=delta.get) if delta else None
    paired_summary = {
        "days": paired,
        "delta_fixed_minus_truthful": delta_stats,
        "positive_days": sum(1 for v in delta.values() if v > 0),
        "positive_share": (sum(1 for v in delta.values() if v > 0)
                           / len(delta)) if delta else None,
        "worst_day": {"load_date": worst, "delta_cny": delta[worst]}
        if worst else None,
        "best_day": {"load_date": max(delta, key=delta.get),
                     "delta_cny": delta[max(delta, key=delta.get)]}
        if delta else None,
    }
    return {
        "sample_days": [{"load_date": d, "price_date": e["price_date"]}
                        for d, e in zip(dates, sample)],
        "not_run": [d for d in dates
                    if all((arm, d) not in fleet for arm in ARMS)],
        "arms": {arm: arm_summary(arm) for arm in ARMS},
        "paired": paired_summary,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--arms", default="truthful,fixed_375")
    parser.add_argument("--days", default=None,
                        help="comma-separated load dates; default runs missing")
    parser.add_argument("--import-truthful", action="store_true",
                        help="copy the M11 replay rows as the truthful arm")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    sample = m10_replay.sample_days()
    if args.list:
        for entry in sample:
            print(entry["load_date"], entry["price_date"])
        return 0

    for arm in args.arms.split(","):
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r}")
    assert 150.0 <= FIXED_375[0] <= 900.0 and 150.0 <= FIXED_375[2] <= 900.0

    rows = load_rows()
    if args.import_truthful:
        rows = import_truthful(rows)
    done = completed(rows)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.days:
        dates = [d.strip() for d in args.days.split(",") if d.strip()]
    else:
        dates = [e["load_date"] for e in sample]
    plan = [(arm, date) for date in dates for arm in arms
            if (arm, date) not in done]
    for index, (arm, date) in enumerate(plan, 1):
        rows = [r for r in rows
                if not (r["case"] == arm and r["load_date"] == date)]
        rows.extend(run_arm(arm, date, args.seconds))
        write(rows, sample)
        print(f"[{index}/{len(plan)}] {arm} {date} done", flush=True)
    if not plan:
        write(rows, sample)
        print("nothing left to run", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
