"""Ten-day clearing record under the rule's bid band.

Walks each measured validation day under the training protocol (24 blocks, 20
periods of lookahead, four committed) with one static quote arm, and records
what the day costs and pays: declared quotes, cleared energy, clearing prices,
the storage buses' settlement prices, the unified settlement point price and
whether the secondary limit fired. Quotes are posted through
`local_da_days_v8`, whose window declares `第四十五条`'s `[0, 1500]` band; the
frozen `local_da_days` window keeps the 0-600 research interval, and running an
arm through it is how a tail quote is shown to have had no clearing path.

Read-only with respect to every frozen artifact. Writes only the JSON named.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import m2_window_replica as replica
from m2_window_replica import (BLOCK_SIZE, N_BLOCKS, NAMES, ROLL_HORIZON, SOC0,
                               TRUTHFUL)
from local_da_days import STORAGE_BUSES, load_pair, window_day
from local_da_days_v8 import CLEARING_BID_BAND_CNY_MWH, window_day_v8
from local_da_settlement_v8 import settle_day_v8, settlement_prices_v8

#: The band the v8 quote map's tail reaches and the frozen window refuses.
TAIL_FLOOR, TAIL_CEILING = 600.0, CLEARING_BID_BAND_CNY_MWH[1]

#: One per-unit quote vector per arm: (charge ask, charge quantity, discharge
#: ask, discharge quantity). `ess17_*` deviates one unit, `all_*` the fleet.
ARMS = {
    "truthful": (0.0, 0.4, 0.0, 0.4),
    "ess17_600": (0.0, 0.4, 600.0, 0.4),
    "ess17_590": (0.0, 0.4, 590.0, 0.4),
    "ess17_620": (0.0, 0.4, 620.0, 0.4),
    "ess17_630": (0.0, 0.4, 630.0, 0.4),
    "ess17_700": (0.0, 0.4, 700.0, 0.4),
    "ess17_900": (0.0, 0.4, 900.0, 0.4),
    "ess17_1200": (0.0, 0.4, 1200.0, 0.4),
    "ess17_1499": (0.0, 0.4, 1499.0, 0.4),
    "ess17_1500": (0.0, 0.4, 1500.0, 0.4),
    "all_900": (0.0, 0.4, 900.0, 0.4),
    "all_1500": (0.0, 0.4, 1500.0, 0.4),
    "pair_200_900": (200.0, 0.4, 900.0, 0.4),
}
SINGLE_UNIT_ARMS = {"ess17_600", "ess17_590", "ess17_620", "ess17_630",
                    "ess17_700", "ess17_900", "ess17_1200", "ess17_1499",
                    "ess17_1500"}


def arm_quotes(arm):
    """The declared vector for every unit; only ESS17 moves in a single arm."""
    vector = np.array(ARMS[arm], float)
    return {nm: (vector.copy() if arm not in SINGLE_UNIT_ARMS or nm == "ESS17"
                 else TRUTHFUL.copy()) for nm in NAMES}


def build(band, pair, t_start, t_end, soc, quotes):
    maker = window_day_v8 if band == "v8" else window_day
    return maker(pair, t_start, t_end, soc=soc, quotes=quotes)


def walk(pair, quotes, band):
    """One day at the protocol's rolling commitment, or the reason it stopped."""
    soc = {nm: SOC0 for nm in NAMES}
    price = np.zeros((96, 33))
    pcc = np.zeros(96)
    generation = {}
    charge = {nm: np.zeros(96) for nm in NAMES}
    discharge = {nm: np.zeros(96) for nm in NAMES}
    pieces = {nm: [] for nm in NAMES}
    final = {}
    gap_blocks = 0
    for block in range(N_BLOCKS):
        t_start = block * BLOCK_SIZE
        day = build(band, pair, t_start, min(t_start + ROLL_HORIZON, 96),
                    soc, quotes)
        try:
            output, dispatch, pricing = replica.clear_window(day)
        except ValueError as error:
            return None, f"refused at block {block}: {error}"
        if output["failure"] is not None:
            return None, f"{output['failure']} block {block}"
        gap_blocks += int(output["gap_solved"])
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
            charge[nm][window] = np.asarray(dispatch["charge"][nm], float)[:n_commit]
            discharge[nm][window] = np.asarray(dispatch["discharge"][nm],
                                               float)[:n_commit]
            pieces[nm].append(np.asarray(dispatch["energy"][nm], float)[:n_commit])
            final[nm] = float(dispatch["energy"][nm][n_commit])
            soc[nm] = replica.carried_soc(final[nm])
    energy = {nm: np.concatenate(pieces[nm] + [[final[nm]]]) for nm in NAMES}
    return {"day": build(band, pair, 0, 96, {nm: SOC0 for nm in NAMES}, quotes),
            "price": price, "pcc": pcc, "generation": generation,
            "charge": charge, "discharge": discharge, "energy": energy,
            "gap_blocks": gap_blocks}, None


def band_stats(day, quotes, charge, discharge):
    """Declared and traded energy whose own leg's ask sits in (600, 1500]."""
    dt = day.dt_hours
    out = {}
    for leg, index in (("charge", 0), ("discharge", 2)):
        flows = charge if leg == "charge" else discharge
        offered = traded = 0.0
        for unit in day.storage:
            nm = unit.name
            ask = float(quotes[nm][index])
            if not TAIL_FLOOR < ask <= TAIL_CEILING:
                continue
            quantity = float(day.bids[nm].charge_quantity_mw[0]
                             if leg == "charge" else day.bids[nm].discharge_quantity_mw[0])
            offered += quantity * day.periods * dt
            traded += float(np.asarray(flows[nm], float).sum()) * dt
        out[leg] = {"offered_mwh": offered, "traded_mwh": traded,
                    "rate": (traded / offered) if offered > 0 else None}
    return out


def day_record(date, arm, band):
    pair = load_pair(date)
    quotes = arm_quotes(arm)
    walk_out, failure = walk(pair, quotes, band)
    record = {"day": date, "arm": arm, "band": band,
              "quotes": {nm: [float(v) for v in quotes[nm]] for nm in NAMES}}
    if failure is not None:
        record.update(status="failed", failure=failure)
        return record
    day = walk_out["day"]
    prices = settlement_prices_v8(day, lmp=walk_out["price"],
                                  generation=walk_out["generation"])
    raw, nodal = prices["nodal_raw"], prices["nodal_post"]
    inventory = float(day.external_price_cny_mwh[-1])
    ledger = settle_day_v8(day, lmp=walk_out["price"],
                           generation=walk_out["generation"],
                           charge=walk_out["charge"],
                           discharge=walk_out["discharge"],
                           energy=walk_out["energy"], pcc_mw=walk_out["pcc"],
                           inventory_price_cny_mwh=inventory)
    record.update(
        status="cleared",
        charge_mwh={nm: float(walk_out["charge"][nm].sum() * day.dt_hours)
                    for nm in NAMES},
        discharge_mwh={nm: float(walk_out["discharge"][nm].sum() * day.dt_hours)
                       for nm in NAMES},
        price_lmp={"min": float(walk_out["price"].min()),
                   "mean": float(walk_out["price"].mean()),
                   "max": float(walk_out["price"].max())},
        nodal={u.name: {"mean_raw": float(raw[:, u.bus].mean()),
                        "mean_post": float(nodal[:, u.bus].mean()),
                        "min_raw": float(raw[:, u.bus].min()),
                        "max_raw": float(raw[:, u.bus].max())}
               for u in day.storage},
        unified_mean=float(prices["unified"].mean()),
        unified_adjusted_mean=float(prices["unified_adjusted"].mean()),
        unified_fallback_periods=len(prices["fallback_periods"]),
        secondary_triggered=bool(prices["secondary"]["triggered"]),
        secondary_status=prices["secondary"]["status"],
        nodal_low_periods=prices["nodal_low_periods"],
        nodal_high_periods=prices["nodal_high_periods"],
        ess_payoff_cny=float(ledger["ess_payoff_cny"]),
        tail_stats=band_stats(day, quotes, walk_out["charge"],
                              walk_out["discharge"]),
        # Kept for the band diff; the report never prints them raw.
        _arrays={nm: {"charge": walk_out["charge"][nm].tolist(),
                      "discharge": walk_out["discharge"][nm].tolist()}
                 for nm in NAMES})
    return record


def diff(legacy_path, v8_path, out_path):
    """Per-day difference between the frozen band and the rule band."""
    legacy = {r["day"]: r for r in json.loads(Path(legacy_path).read_text())["records"]}
    v8 = {r["day"]: r for r in json.loads(Path(v8_path).read_text())["records"]}
    rows = []
    for date in sorted(v8):
        old, new = legacy.get(date), v8[date]
        row = {"day": date, "arm": new["arm"],
               "legacy_status": old["status"] if old else "not run",
               "v8_status": new["status"]}
        if old and old["status"] == "cleared" and new["status"] == "cleared":
            row["max_abs_charge_mw"] = max(
                float(np.max(np.abs(np.subtract(old["_arrays"][nm]["charge"],
                                                new["_arrays"][nm]["charge"]))))
                for nm in NAMES)
            row["max_abs_discharge_mw"] = max(
                float(np.max(np.abs(np.subtract(old["_arrays"][nm]["discharge"],
                                                new["_arrays"][nm]["discharge"]))))
                for nm in NAMES)
            row["ess_payoff_delta_cny"] = new["ess_payoff_cny"] - old["ess_payoff_cny"]
            row["unified_mean_delta"] = new["unified_mean"] - old["unified_mean"]
        rows.append(row)
    Path(out_path).write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "diff"))
    parser.add_argument("--band", default="v8", choices=("v8", "legacy"))
    parser.add_argument("--arms", default="truthful")
    parser.add_argument("--days", default="")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--legacy", default="")
    parser.add_argument("--v8", default="")
    args = parser.parse_args(argv)
    if args.mode == "diff":
        diff(args.legacy, args.v8, args.out)
        return 0
    dates = ([d for d in args.days.split(",") if d]
             or replica.block_dates("validation")[:args.limit])
    records = []
    for arm in [a for a in args.arms.split(",") if a]:
        for date in dates:
            record = day_record(date, arm, args.band)
            records.append(record)
            print(date, arm, record["status"],
                  record.get("failure", ""), flush=True)
    Path(args.out).write_text(json.dumps({"band": args.band, "records": records},
                                         indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
