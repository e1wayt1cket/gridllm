"""What the two settlement price limits do to a cleared validation day.

Walks each validation day under the training protocol (24 blocks, truthful
quotes, four committed periods per block) using the M2 replica's clearing
options, assembles the day's 96 committed periods, and reports:

* how many nodal prices the `[200, 1500]` clamp moves;
* whether the 96-point unified settlement point mean leaves `[234.6, 547.4]`,
  which direction, how many periods the replacement set covers, its hitting
  value, and the per-period nodal scale factor;
* the fleet and per-unit payoff before and after the limits, and the ledger's
  closure;
* the PROJECT_ASSUMPTION sensitivity: what changes if the storage fleet is
  counted as generation side in the unified price's weights.

Read-only with respect to every frozen artifact. Writes only the JSON the
caller names.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import m2_window_replica as replica
from m2_window_replica import (BLOCK_SIZE, E_MAX_MWH, N_BLOCKS, PRICE_REF_CNY_MWH,
                               ROLL_HORIZON, SOC0, TRUTHFUL, block_dates)
from local_da_accounting import unit_cash
from local_da_days import load_pair, window_day
from local_da_settlement_v8 import (NODAL_HIGH, NODAL_LOW, secondary_limited,
                                    settle_day_v8, settlement_prices_v8,
                                    unified_settlement_price)


def walk_day(pair):
    """Truthful full day: prices, dispatch, energy path and gateway import."""
    soc = {nm: SOC0 for nm in replica.NAMES}
    price = np.zeros((96, 33))
    generation, charge, discharge, pcc = {}, {}, {}, np.zeros(96)
    pieces = {nm: [] for nm in replica.NAMES}
    final = {}
    for block in range(N_BLOCKS):
        t_start = block * BLOCK_SIZE
        quotes = {nm: TRUTHFUL.copy() for nm in replica.NAMES}
        day = window_day(pair, t_start, min(t_start + ROLL_HORIZON, 96),
                         soc=soc, quotes=quotes)
        output, dispatch, pricing = replica.clear_window(day)
        if output["failure"] is not None:
            return None, f"{output['failure']} block {block}"
        n_commit = min(BLOCK_SIZE, 96 - t_start)
        window = slice(t_start, t_start + n_commit)
        price[window] = pricing["lmp_cny_mwh"][:n_commit]
        pcc[window] = np.asarray(dispatch["pcc_mw"], float)[:n_commit]
        for generator in day.generators:
            generation.setdefault(generator.name, np.zeros(96))
            generation[generator.name][window] = np.asarray(
                dispatch["generation"][generator.name], float)[:n_commit]
        for unit in day.storage:
            nm = unit.name
            charge.setdefault(nm, np.zeros(96))[window] = np.asarray(
                dispatch["charge"][nm], float)[:n_commit]
            discharge.setdefault(nm, np.zeros(96))[window] = np.asarray(
                dispatch["discharge"][nm], float)[:n_commit]
            pieces[nm].append(np.asarray(dispatch["energy"][nm], float)[:n_commit])
            final[nm] = float(dispatch["energy"][nm][n_commit])
            soc[nm] = replica.carried_soc(final[nm])
    energy = {nm: np.concatenate(pieces[nm] + [[final[nm]]]) for nm in replica.NAMES}
    # The window day is 20 periods long; settlement needs the whole day's own
    # load and availability arrays, which only a full-length day carries.
    day = window_day(pair, 0, 96, soc={nm: SOC0 for nm in replica.NAMES},
                     quotes={nm: TRUTHFUL.copy() for nm in replica.NAMES})
    return {"day": day, "price": price, "generation": generation,
            "charge": charge, "discharge": discharge, "energy": energy,
            "pcc": pcc, "soc_end": dict(soc)}, None


def raw_payoffs(day, price, charge, discharge, energy, inventory_price):
    """The v7 ledger on the clearing's own duals, for the before/after pair."""
    units = {u.name: unit_cash(day, u, charge=charge[u.name],
                               discharge=discharge[u.name],
                               price=price[:, u.bus],
                               energy=energy[u.name],
                               inventory_price_cny_mwh=inventory_price)
             for u in day.storage}
    return {"units": units,
            "consumer": float((price * day.active_load_mw).sum()
                              * day.dt_hours)}


def day_record(pair_id, walked, *, include_storage=False):
    day = walked["day"]
    dt = day.dt_hours
    price, generation = walked["price"], walked["generation"]
    inventory_price = float(day.external_price_cny_mwh[-1])
    generation = {g.name: generation[g.name] for g in day.generators}

    prices = settlement_prices_v8(day, lmp=price, generation=generation)
    ledger = settle_day_v8(day, lmp=price, generation=generation,
                           charge=walked["charge"],
                           discharge=walked["discharge"],
                           energy=walked["energy"], pcc_mw=walked["pcc"],
                           inventory_price_cny_mwh=inventory_price)
    raw = raw_payoffs(day, price, walked["charge"], walked["discharge"],
                      walked["energy"], inventory_price)

    # The declared PROJECT_ASSUMPTION variant: the fleet joins the weights.
    variant = None
    if include_storage:
        weights = {**generation}
        for nm in walked["charge"]:
            weights[nm] = np.maximum(walked["discharge"][nm]
                                     - walked["charge"][nm], 0.0)
        nodal = np.clip(price, NODAL_LOW, NODAL_HIGH)
        series = np.zeros(96)
        total = np.zeros(96)
        for generator in day.generators:
            if generator.name not in weights:
                continue
            out = np.maximum(weights[generator.name], 0.0)
            series += out * nodal[:, generator.bus]
            total += out
        for nm in walked["charge"]:
            series += weights[nm] * nodal[:, replica.STORAGE_BUSES[
                replica.NAMES.index(nm)]]
            total += weights[nm]
        base = np.divide(series, total, out=np.zeros(96), where=total > 0)
        adjusted, info = secondary_limited(base)
        variant = {"unified_mean": float(base.mean()),
                   "adjusted_mean": float(adjusted.mean()),
                   "triggered": info["triggered"],
                   "direction": info["direction"],
                   "replaced_count": info["replaced_count"]}

    secondary = prices["secondary"]
    return {
        "pair": pair_id,
        "lmp_mean": float(price.mean()),
        "lmp_min": float(price.min()), "lmp_max": float(price.max()),
        "nodal_low_periods": prices["nodal_low_periods"],
        "nodal_high_periods": prices["nodal_high_periods"],
        "unified_mean_raw_mean": float(prices["nodal"].mean()),
        "unified_mean": float(prices["unified"].mean()),
        "unified_min": float(prices["unified"].min()),
        "unified_max": float(prices["unified"].max()),
        "fallback_periods": len(prices["fallback_periods"]),
        "secondary": {k: secondary[k] for k in
                      ("triggered", "direction", "target", "replaced_count",
                       "hitting_value", "mean_before", "mean_after", "status")},
        "ratio_min": float(prices["ratio"].min()),
        "ratio_max": float(prices["ratio"].max()),
        "nodal_post_max": float(prices["nodal_post"].max()),
        "raw_consumer": raw["consumer"],
        "raw_fleet": float(sum(u["economic_payoff_cny"]
                               for u in raw["units"].values())),
        "raw_units": {nm: u["economic_payoff_cny"] for nm, u in raw["units"].items()},
        "raw_net_cash": float(sum(u["net_cash_cny"] for u in raw["units"].values())),
        "v8_consumer": ledger["consumer_payment_cny"],
        "v8_fleet": ledger["ess_payoff_cny"],
        "v8_units": {nm: u["economic_payoff_cny"] for nm, u in ledger["units"].items()},
        "v8_net_cash": ledger["ess_net_payment_cny"],
        "operator_residual": ledger["operator_residual_cny"],
        "closure": ledger["cash_closure_residual_cny"],
        "charge_mwh": float(sum(float(np.sum(v)) for v in walked["charge"].values()) * dt),
        "discharge_mwh": float(sum(float(np.sum(v)) for v in walked["discharge"].values()) * dt),
        "variant": variant,
        "_energy": walked["energy"], "_charge": walked["charge"],
        "_discharge": walked["discharge"], "_pcc": walked["pcc"],
        "_price": price, "_day": day, "_generation": generation,
        "_inventory_price": inventory_price,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", default="",
                        help="comma-separated load dates; default validation block")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--include-storage", action="store_true")
    parser.add_argument("--npz", default="",
                        help="save each day's walked arrays here for recall")
    args = parser.parse_args(argv)
    dates = ([d for d in args.days.split(",") if d]
             or block_dates("validation")[:args.limit])
    records, failures = [], []
    for date in dates:
        pair = load_pair(date)
        walked, failure = walk_day(pair)
        if failure is not None:
            failures.append({"day": date, "failure": failure})
            print(date, "FAILED", failure, flush=True)
            continue
        record = day_record(f"{pair['load_date']}|{pair['price_date']}", walked,
                            include_storage=args.include_storage)
        if args.npz:
            arrays = {"price": walked["price"], "pcc": walked["pcc"],
                      "external": walked["day"].external_price_cny_mwh,
                      "load": walked["day"].active_load_mw}
            for prefix, mapping in (("charge", walked["charge"]),
                                    ("discharge", walked["discharge"]),
                                    ("energy", walked["energy"]),
                                    ("gen", walked["generation"])):
                arrays.update({f"{prefix}_{name}": curve
                               for name, curve in mapping.items()})
            prefix = Path(args.npz)
            np.savez(prefix.with_name(f"{prefix.stem}_{date}.npz"), **arrays)
        records.append(record)
        print(date, "unified", round(record["unified_mean"], 2),
              "triggered", record["secondary"]["triggered"],
              "replaced", record["secondary"]["replaced_count"],
              "clamp", record["nodal_low_periods"] // 33,
              "fleet", round(record["raw_fleet"], 2),
              "->", round(record["v8_fleet"], 2), flush=True)
    for record in records:
        for key in [k for k in record if k.startswith("_")]:
            record.pop(key)
    payload = {"days": dates, "failures": failures, "records": records}
    Path(args.out).write_text(json.dumps(payload, indent=1, allow_nan=False),
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
