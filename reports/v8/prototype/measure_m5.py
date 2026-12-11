"""What the three economic benchmarks say about a cleared validation day.

Reads the day arrays `measure_m4.py --npz` saves and compares, per unit:

* the realised truthful trade's average sale and purchase price, at the raw
  duals and at the settlement prices the rule's limits produce;
* the cost-basis ask at the day's declared external price;
* the opportunity-cost ask from a dynamic program over the *forecast* curve
  (the declared external price), with the terminal stock valued at its declared
  price;
* the perfect-foresight net revenue on the *realised* storage-bus price, the
  offline upper bound.

Read-only with respect to every frozen artifact; writes only the JSON named.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from local_da_benchmark_v8 import (cost_basis_ask, perfect_foresight,
                                   water_values)
from local_da_days import STORAGE_BUSES, load_pair, window_day
from local_da_settlement_v8 import (NODAL_HIGH, NODAL_LOW,
                                    settlement_prices_v8)

TRUTHFUL = {f"ESS{bus}": np.array([0.0, 0.4, 0.0, 0.4])
            for bus in STORAGE_BUSES}

#: Below this the leg is numerically shut (solver noise reaches 1e-8 MW), and a
#: volume-weighted price over it is meaningless.
FLOW_TOL_MWH = 1e-6


def _volume_weighted(prices, flows):
    flows = np.maximum(np.asarray(flows, float), 0.0)
    total = float(flows.sum())
    return float(np.dot(prices, flows) / total) if total > FLOW_TOL_MWH else float("nan")


def _full_day(pair):
    return window_day(pair, 0, 96, soc={nm: 0.5 for nm in TRUTHFUL},
                      quotes=TRUTHFUL)


def day_record(path, pair):
    z = np.load(path)
    day = _full_day(pair)
    price = z["price"]
    generation = {g.name: z[f"gen_{g.name}"] for g in day.generators}
    prices = settlement_prices_v8(day, lmp=price, generation=generation)
    nodal = prices["nodal"]
    inventory_price = float(day.external_price_cny_mwh[-1])
    rows = {}
    for unit in day.storage:
        nm = unit.name
        charge = z[f"charge_{nm}"]
        discharge = z[f"discharge_{nm}"]
        energy = z[f"energy_{nm}"]
        raw_bus = price[:, unit.bus]
        settled_bus = nodal[:, unit.bus]
        lam = water_values(day.external_price_cny_mwh, unit, energy,
                           inventory_price_cny_mwh=inventory_price)
        eta = unit.eta_charge * unit.eta_discharge
        opportunity = lam / unit.eta_discharge + unit.degradation_cny_mwh * (
            1.0 + 1.0 / eta)
        foresight = perfect_foresight(raw_bus, unit,
                                      inventory_price_cny_mwh=inventory_price)
        dt = day.dt_hours
        rows[nm] = {
            "sale_price_raw": _volume_weighted(raw_bus, discharge),
            "sale_price_settled": _volume_weighted(settled_bus, discharge),
            "buy_price_raw": _volume_weighted(raw_bus, charge),
            "buy_price_settled": _volume_weighted(settled_bus, charge),
            "cost_basis_median": float(np.median(
                cost_basis_ask(unit, day.external_price_cny_mwh))),
            "opportunity_median": float(np.median(opportunity)),
            "opportunity_first": float(opportunity[0]),
            "foresight_net": float(foresight["net_revenue_cny"]),
            "realised_net_raw": float(
                (np.dot(raw_bus, discharge - charge)
                 - unit.degradation_cny_mwh * (charge + discharge).sum())
                * dt + (energy[-1] - energy[0]) * inventory_price),
            "realised_net_settled": float(
                (np.dot(settled_bus, discharge - charge)
                 - unit.degradation_cny_mwh * (charge + discharge).sum())
                * dt + (energy[-1] - energy[0]) * inventory_price),
            "charge_mwh": float(np.maximum(charge, 0.0).sum() * dt),
            "discharge_mwh": float(np.maximum(discharge, 0.0).sum() * dt),
        }
    # Fleet-level prices are volume-weighted over all four units: one number per
    # day, because "what the fleet paid" is a quantity-weighted question.
    fleet = {}
    for key, arr in (("raw", price), ("settled", nodal)):
        for leg, flows in (("buy", "charge"), ("sale", "discharge")):
            legs = {nm: np.maximum(z[f"{flows}_{nm}"], 0.0) for nm in rows}
            volume = sum(float(v.sum()) for v in legs.values())
            cash = sum(float(np.dot(arr[:, unit.bus], legs[unit.name]))
                       for unit in day.storage)
            fleet[f"{leg}_{key}"] = (cash / volume if volume > FLOW_TOL_MWH
                                     else float("nan"))
    for leg in ("charge", "discharge"):
        fleet[f"{leg}_mwh"] = float(sum(
            np.maximum(z[f"{leg}_{nm}"], 0.0).sum() for nm in rows)
            * day.dt_hours)
    return {"pair": f"{pair['load_date']}|{pair['price_date']}",
            "external_mean": float(np.mean(day.external_price_cny_mwh)),
            "lmp_mean": float(price.mean()),
            "settled_mean": float(nodal.mean()),
            "fleet": fleet,
            "units": rows}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True,
                        help="path prefix measure_m4.py --npz wrote")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    records = []
    for path in sorted(Path().glob(f"{args.npz}_*.npz")):
        date = path.stem.rsplit("_", 1)[-1]
        records.append(day_record(path, load_pair(date)))
        print(date, "ok", flush=True)
    # NaN marks a leg the day never used; keep it rather than invent a price.
    Path(args.out).write_text(json.dumps({"records": records}, indent=1,
                                         allow_nan=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
