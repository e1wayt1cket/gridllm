"""The opportunity-cost and upper-bound benchmarks on the three measured days.

Two objects, kept apart:

* `water_values` on the day's declared external curve is the opportunity cost
  of a stored MWh along the truthful dispatch path -- the floor an ask has to
  cover. It is computed from a published input, so it is executable.
* `perfect_foresight` on the day's settled nodal price is the best a
  price-taking unit could have done with hindsight. It is an upper bound on
  any policy in this settlement, never an input to one.

The external price is not the price this market pays: settlement pays the
clamped, secondary-limited nodal series, which on a low-price day is flatter
than the external curve. So a DP run on the external curve answers "what is the
stored energy worth", and only the nodal DP answers "what could the day pay".

Read-only with respect to every frozen artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from local_da_benchmark_v8 import cost_basis_ask, perfect_foresight, water_values
from local_da_days import load_pair
from local_da_settlement_v8 import settle_day_v8
from measure_m5a import walk

UNITS = ("ESS17", "ESS9")
DATES = ("2021-10-18", "2021-12-04", "2021-12-14")
TRUTHFUL_QUOTES = {nm: np.array([0.0, 0.4, 0.0, 0.4])
                   for nm in ("ESS9", "ESS14", "ESS17", "ESS27")}


def day_benchmark(date):
    pair = load_pair(date)
    out, failure = walk(pair, TRUTHFUL_QUOTES, "v8")
    if failure is not None:
        return {"day": date, "status": "failed", "failure": failure}
    day = out["day"]
    external = np.asarray(day.external_price_cny_mwh, float)
    inventory_price = float(external[-1])
    ledger = settle_day_v8(day, lmp=out["price"], generation=out["generation"],
                           charge=out["charge"], discharge=out["discharge"],
                           energy=out["energy"], pcc_mw=out["pcc"],
                           inventory_price_cny_mwh=inventory_price)
    rows = {}
    for unit in day.storage:
        if unit.name not in UNITS:
            continue
        water = water_values(external, unit, out["energy"][unit.name],
                             inventory_price_cny_mwh=inventory_price)
        offline = perfect_foresight(
            np.asarray(ledger["prices"]["nodal_post"], float)[:, unit.bus],
            unit, inventory_price_cny_mwh=inventory_price)
        rows[unit.name] = {
            "truthful_payoff_cny": ledger["units"][unit.name]["economic_payoff_cny"],
            "offline_upper_bound_cny": float(offline["net_revenue_cny"]),
            "cost_basis_ask_at_mean_cny_mwh":
                float(np.mean(cost_basis_ask(unit, external))),
            "water_value_min_cny_mwh": float(np.min(water)),
            "water_value_mean_cny_mwh": float(np.mean(water)),
            "water_value_max_cny_mwh": float(np.max(water)),
            "inventory_price_cny_mwh": inventory_price,
        }
    return {"day": date, "status": "cleared",
            "external_price_mean": float(external.mean()),
            "units": rows}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c/benchmark.json")
    args = parser.parse_args(argv)
    records = [day_benchmark(date) for date in DATES]
    Path(args.out).write_text(json.dumps({"records": records}, indent=1),
                              encoding="utf-8")
    for record in records:
        print(record["day"], record["status"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
