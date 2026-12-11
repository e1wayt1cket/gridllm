"""M11 resumable replay: one row set per day, written after every day.

The fourteen days and the row schema are the M10 replay's. This runner adds
three things the stopped run needed:

* a subset selector (`--days`) so the replay can be fed one batch at a time;
* append-and-skip: a day already carrying a FLEET day row is not re-run;
* the 2021-09-02 no-storage case cleared with the storage tuple actually
  removed, instead of zero quotes, which is a different physical question.

The window cases write case-level FLEET rows only; the day rows carry the
per-unit settlement ledger.

Diagnostic only. Nothing here trains, selects or qualifies a policy.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import grid  # noqa: F401  ortools must load before pandas on this platform

import m10_replay
from local_da_days import load_pair
from local_da_days_v8 import window_day_v8
from rl_da_env import GAP_TOLERANCE, SOC0
from rl_da_env_v8 import clear_window_v8

OUT_CSV = ROOT / "reports/v8/M11_replay.csv"
OUT_JSON = ROOT / "reports/v8/M11_replay_summary.json"
FIELDS = m10_replay.FIELDS

EP170_SOC = {"ESS9": 0.10000133801334384, "ESS14": 0.12294395633432725,
             "ESS17": 0.10634637600241749, "ESS27": 0.1437499702949186}
EP170_QUOTES = {
    "ESS9": np.array([0.0006035719998180866, 1.3351440202313825e-06,
                      0.0, 0.4]),
    "ESS14": np.array([0.0, 0.4, 0.0, 0.4]),
    "ESS17": np.array([0.0, 0.4, 0.05290307477116585,
                       0.39999839663505554]),
    "ESS27": np.array([0.0, 0.4, 0.0, 0.4]),
}


def load_rows():
    if not OUT_CSV.exists():
        return []
    with OUT_CSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def completed_days(rows):
    return {row["load_date"] for row in rows
            if row["case"] == "day" and row["unit"] == "FLEET"
            and row["status"] in ("cleared", "aborted")}


def write(rows, sample):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps(summarize(rows, sample), indent=2),
                        encoding="utf-8")


def summarize(rows, sample):
    day_rows = [r for r in rows if r["case"] == "day" and r["unit"] == "FLEET"]
    done = {r["load_date"] for r in day_rows
            if r["status"] in ("cleared", "aborted")}
    cleared = [r for r in day_rows if r["status"] == "cleared"]
    fleet = [r for r in day_rows if r["unit"] == "FLEET"]
    values = {key: [float(r[key]) for r in cleared if r[key] not in (None, "")]
              for key in ("raw_lmp_payoff_cny", "settlement_cash_cny",
                          "degradation_cny", "terminal_inventory_cny",
                          "new_reward_cny")}
    return {
        "sample_days": [entry["load_date"] for entry in sample],
        "day_status": {r["load_date"]: {"status": r["status"],
                                        "failure": r["failure"]}
                       for r in fleet},
        "not_run": [entry["load_date"] for entry in sample
                    if entry["load_date"] not in done],
        "days_completed": len(done),
        "days_cleared": len(cleared),
        "days_aborted": len(day_rows) - len(cleared),
        "cases": [{"case": r["case"], "load_date": r["load_date"],
                   "status": r["status"], "failure": r["failure"],
                   "note": r["note"]}
                  for r in rows if r["case"] != "day" and r["unit"] == "FLEET"],
        "fleet": {key: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                        "min": float(np.min(v)), "max": float(np.max(v)),
                        "n": len(v)} for key, v in values.items() if v},
        "replay_written_days": sorted({r["load_date"] for r in day_rows
                                       if str(r["replay_written"]) == "True"}),
    }


def record_window_case(case, load_date, out, note):
    row = m10_replay._empty(load_date, case)
    row.update(
        price_date=load_pair(load_date).get("price_date", ""),
        status="cleared" if out["failure"] is None else "aborted",
        failure=out["failure"] or "",
        price_status=out.get("price_status"),
        price_qualification=out.get("price_qualification"),
        physical_audit=(out.get("physical_audit") or {}).get("passed"),
        ac_replay=(out.get("ac_replay") or {}).get("passed"),
        replay_written=False, note=note)
    return row


def no_storage_case(load_date, seconds):
    """The day cleared with no storage units at all: is the load servable?"""
    pair = load_pair(load_date)
    quotes = {nm: np.array(m10_replay.TRUTHFUL, dtype=float)
              for nm in ("ESS9", "ESS14", "ESS17", "ESS27")}
    day = window_day_v8(pair, 0, 96, soc={nm: SOC0 for nm in quotes},
                        quotes=quotes)
    day = replace(day, storage=(), bids={})
    out = clear_window_v8(day, seconds=seconds, gap_tolerance=GAP_TOLERANCE)
    return record_window_case(
        "no_storage", load_date, out,
        "storage tuple removed; feasibility of the day itself, not a quote "
        "restriction")


def with_storage_case(load_date, seconds):
    """The same day with the fleet present and truthful, one 96-period window."""
    pair = load_pair(load_date)
    quotes = {nm: np.array(m10_replay.TRUTHFUL, dtype=float)
              for nm in ("ESS9", "ESS14", "ESS17", "ESS27")}
    day = window_day_v8(pair, 0, 96, soc={nm: SOC0 for nm in quotes},
                        quotes=quotes)
    out = clear_window_v8(day, seconds=seconds, gap_tolerance=GAP_TOLERANCE)
    return record_window_case(
        "with_storage_window", load_date, out,
        "the same day with the fleet and truthful quotes; one static 96-period "
        "window, not the rolling day")


def price_cert_case(seconds):
    """Episode-170 block 22 with its recorded SOC: the certificate must refuse."""
    pair = load_pair("2021-12-24")
    day = window_day_v8(pair, 88, 96, soc=EP170_SOC, quotes=EP170_QUOTES)
    out = clear_window_v8(day, seconds=seconds, gap_tolerance=GAP_TOLERANCE)
    return record_window_case(
        "price_cert_failure", "2021-12-24", out,
        "recorded episode-170 block 22 SOC and quotes; refusal expected")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--days", default=None,
                        help="comma-separated load dates; default runs missing")
    parser.add_argument("--cases", action="store_true",
                        help="run the window cases instead of the day replay")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    sample = m10_replay.sample_days()
    if args.list:
        for entry in sample:
            print(entry["load_date"], entry["price_date"])
        return 0

    rows = load_rows()
    done = completed_days(rows)
    if args.cases:
        new = [no_storage_case("2021-09-02", max(args.seconds, 60.0)),
               with_storage_case("2021-09-02", max(args.seconds, 60.0)),
               price_cert_case(max(args.seconds, 60.0))]
        rows = [r for r in rows if r["case"] == "day"] + new
        write(rows, sample)
        print(json.dumps(summarize(rows, sample)["cases"], indent=2))
        return 0

    if args.days:
        wanted = [date.strip() for date in args.days.split(",") if date.strip()]
    else:
        wanted = [entry["load_date"] for entry in sample
                  if entry["load_date"] not in done]
    total = len(wanted)
    for index, date in enumerate(wanted, 1):
        pair = load_pair(date)
        rows = [r for r in rows if not (r["case"] == "day"
                                        and r["load_date"] == date)]
        rows.extend(m10_replay.run_day(pair, args.seconds))
        write(rows, sample)
        print(f"[{index}/{total}] {date} done", flush=True)
    if not wanted:
        write(rows, sample)
        print("nothing left to run", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
