"""Quote-cap sweep on the M2 replica: what a raised discharge ask is worth.

The action box the learner carries stops the discharge price at 300 CNY/MWh
(`da_quote_map_v5.ACTION_BOX_HIGH`, `rl_spec_v7.ACTION_STORAGE_QUOTE_V5`), while
the rule's declaration band reaches 1500 (`第四十五条`, `附件六 第六节 说明 5`).
The clearing itself imposes no band, so a declaration above the box is a legal
market action the learner simply cannot express; this sweep posts it directly.

Arms:
  * `ess17_<cap>`  - one unit asks exactly `cap`, the other three stay truthful.
  * `all_<cap>`    - every unit asks `cap`.
  * `charge_<cap>` - one unit declares that value for charging and asks 1500 on
                     the discharge leg, so only the charge leg can trade.

Everything else is fixed: same days, same load and price curves, same initial
SOC, same clearing options, truthful quotes from the non-deviating units. No
training, and no frozen artifact is written.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

import m2_window_replica as replica
from m2_window_replica import NAMES, TRUTHFUL, load_pair, run_day

#: The box ceiling plus the five levels the brief names.
CAPS = (300, 400, 600, 900, 1200, 1500)
DEFAULT_DAYS = "2021-12-04,2021-10-18,2021-12-21,2021-12-25"

#: `local_da_days.window_day` declares the clearing's bid interval as 0-600
#: (positional `0., 600.`), so a quote above 600 is rejected before the solve.
#: Every arm here clears against the rule's own band instead, held equal across
#: arms: the interval is a market constant, and only the declared ask varies.
RULE_BAND = 1500.0

_original_window_day = replica.window_day


def _rule_band_window_day(pair, t_start, t_end, *, soc, quotes):
    day = _original_window_day(pair, t_start, t_end, soc=soc, quotes=quotes)
    return dataclasses.replace(day, bid_price_upper=RULE_BAND)


replica.window_day = _rule_band_window_day


def declare(*, charge_price=0.0, discharge_price=300.0, quantity=0.4, units=None):
    """The deviating units post one legal single-segment vector every block."""
    if not discharge_price > charge_price:
        raise ValueError("a legal curve needs discharge_price > charge_price")
    vector = np.array([charge_price, quantity, discharge_price, quantity], float)

    def choose(block, state):
        return {nm: (vector.copy() if units is None or nm in units
                     else TRUTHFUL.copy()) for nm in NAMES}
    return choose


def run_arm(pairs, choose, label):
    days = []
    for pair in pairs:
        day = run_day(pair, choose, trace=True)
        rows = day["rows"]
        days.append({
            "pair": day["pair"],
            "failure": day["failure"],
            "fleet": day["fleet"],
            "payoff": day["payoff"],
            "charge_mwh": day["charge_mwh"],
            "discharge_mwh": day["discharge_mwh"],
            "lmp_mean": float(np.mean([r["lmp_mean"] for r in rows])) if rows else None,
            "lmp_max": float(max(r["lmp_max"] for r in rows)) if rows else None,
            "soc_peak_charge_blocks": sum(
                1 for r in rows if sum(r["charge_mwh"].values()) > 1e-9),
        })
        print(f"{label} {day['pair']} fleet={day['fleet']} "
              f"failure={day['failure']}", flush=True)
    return {"label": label, "days": days}


def summarize(results):
    """Pair every arm with the truthful arm on the same days."""
    base = {d["pair"]: d for d in results["truthful"]["days"]}
    rows = []
    for label, payload in results.items():
        if label == "truthful":
            continue
        arm = {d["pair"]: d for d in payload["days"]}
        paired = [p for p in base if p in arm
                  and base[p]["fleet"] is not None and arm[p]["fleet"] is not None]
        rows.append({
            "label": label,
            "n_days": len(paired),
            "delta_fleet": float(np.mean([arm[p]["fleet"] - base[p]["fleet"]
                                          for p in paired])) if paired else None,
            "per_day_delta": {p: arm[p]["fleet"] - base[p]["fleet"] for p in paired},
            "ess17_delta": float(np.mean([arm[p]["payoff"]["ESS17"]
                                          - base[p]["payoff"]["ESS17"]
                                          for p in paired])) if paired else None,
            "dispatch_mwh": {p: round(arm[p]["discharge_mwh"]["ESS17"], 3)
                             for p in paired},
            "charge_mwh": {p: round(arm[p]["charge_mwh"]["ESS17"], 3)
                           for p in paired},
            "lmp_max": {p: arm[p]["lmp_max"] for p in paired},
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", default=DEFAULT_DAYS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arms", default="cap",
                        choices=("cap", "all", "charge", "charge_at_300"))
    parser.add_argument("--caps", default="",
                        help="comma-separated cap subset; default is CAPS")
    args = parser.parse_args(argv)
    caps = ([float(v) for v in args.caps.split(",") if v] if args.caps else CAPS)
    pairs = [load_pair(day) for day in args.days.split(",")]
    results = {}
    if args.arms == "cap":
        results["truthful"] = run_arm(
            pairs, lambda b, s: {nm: TRUTHFUL.copy() for nm in NAMES}, "truthful")
        for cap in caps:
            label = f"ess17_{cap:g}"
            results[label] = run_arm(
                pairs, declare(discharge_price=cap, units={"ESS17"}), label)
    elif args.arms == "all":
        for cap in (600, 1500):
            results[f"all_{cap}"] = run_arm(
                pairs, declare(discharge_price=cap), f"all_{cap}")
    elif args.arms == "charge_at_300":
        # The charge leg moved against a discharge ask the ledger says is active,
        # so the charge verdict is not entangled with a withdrawn discharge leg.
        for value in (150, 250):
            results[f"cp{value}_dp300"] = run_arm(
                pairs, declare(charge_price=value, discharge_price=300,
                               units={"ESS17"}), f"cp{value}_dp300")
    else:
        for value in (150, 600):
            results[f"charge_{value}"] = run_arm(
                pairs, declare(charge_price=value, discharge_price=1500,
                               units={"ESS17"}), f"charge_{value}")
    payload = {"days": args.days, "arms": args.arms, "results": results,
               "rows": summarize(results) if args.arms == "cap" else []}
    Path(args.out).write_text(json.dumps(payload, indent=1, allow_nan=False),
                              encoding="utf-8")
    for row in payload["rows"]:
        print(row["label"], round(row["delta_fleet"] or 0.0, 2),
              "own", round(row["ess17_delta"] or 0.0, 2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
