"""One participant's settled payoff under one declared quote.

A candidate is a four-entry quote vector (charge ask, charge quantity,
discharge ask, discharge quantity) posted unchanged in every block of the day.
The other three units stay at the v8 truthful vector. The payoff is the v8
settlement's `economic_payoff_cny` for that participant on that day, so the
objective is the ledger, not a clearing objective and not a reward.

D4 (one daily declaration or one per block) is undecided, so a candidate
describes a day-level declaration inside this simulation only. Nothing here is
a deployable rule.

Read-only with respect to every frozen artifact.
"""

from __future__ import annotations

import numpy as np

from m2_window_replica import E_MAX_MWH, NAMES, TRUTHFUL
from local_da_days import load_pair
from local_da_settlement_v8 import legal_quote_order, settle_day_v8
from measure_m5a import TAIL_FLOOR, TAIL_CEILING, walk


def quote_bounds(unit):
    """The executable box: `第四十五条`'s band, the map's quantity range."""
    return np.array([0.0, 0.0, 0.0, 0.0]), np.array([1499.0, 0.4, 1500.0, 0.4])


def to_quote(x, low, high):
    """Clip into the box, then apply the rule's leg ordering.

    The charge leg stops below the ceiling so the ordering projection's
    `+ORDERING_EPS` cannot push the discharge leg past the declared band.
    """
    return legal_quote_order(np.clip(np.asarray(x, float), low, high))


def quotes_for(unit, quote):
    """Every unit truthful except `unit`, which declares `quote`."""
    out = {nm: TRUTHFUL.copy() for nm in NAMES}
    out[unit] = np.asarray(quote, float).copy()
    return out


def day_record(date, unit, x, low, high):
    """One day walked under the protocol, settled, and reduced to its metrics."""
    quote = to_quote(x, low, high)
    pair = load_pair(date)
    out, failure = walk(pair, quotes_for(unit, quote), "v8")
    record = {"day": date, "unit": unit,
              "quote": [float(v) for v in quote]}
    if failure is not None:
        record.update(status="failed", failure=failure)
        return record
    day = out["day"]
    inventory_price = float(day.external_price_cny_mwh[-1])
    ledger = settle_day_v8(day, lmp=out["price"], generation=out["generation"],
                           charge=out["charge"], discharge=out["discharge"],
                           energy=out["energy"], pcc_mw=out["pcc"],
                           inventory_price_cny_mwh=inventory_price)
    cash = ledger["units"][unit]
    path = np.asarray(out["energy"][unit], float)
    declared = {"charge": float(quote[1]) * day.periods * day.dt_hours,
                "discharge": float(quote[3]) * day.periods * day.dt_hours}
    traded = {"charge": cash["charge_mwh"], "discharge": cash["discharge_mwh"]}
    record.update(
        status="cleared",
        payoff_cny=cash["economic_payoff_cny"],
        fleet_payoff_cny=ledger["ess_payoff_cny"],
        revenue_cny=cash["revenue_cny"], purchase_cny=cash["purchase_cny"],
        degradation_cny=cash["degradation_cny"],
        inventory_value_cny=cash["inventory_value_cny"],
        inventory_price_cny_mwh=inventory_price,
        operator_residual_cny=ledger["operator_residual_cny"],
        soc_start=float(path[0]) / E_MAX_MWH,
        soc_end=float(path[-1]) / E_MAX_MWH,
        traded_mwh=traded, declared_mwh=declared,
        fill_rate={leg: (traded[leg] / declared[leg]) if declared[leg] > 0 else None
                   for leg in ("charge", "discharge")},
        tail=tail_stats(quote, traded),
        gap_blocks=out["gap_blocks"],
        tail_blocks=24)
    return record


def tail_stats(quote, traded):
    """Declared and traded energy whose own leg's ask sits in (600, 1500]."""
    out = {}
    per_day = 96 * 0.25
    for leg, index in (("charge", 0), ("discharge", 2)):
        ask = float(quote[index])
        if TAIL_FLOOR < ask <= TAIL_CEILING:
            out[leg] = {"ask": ask,
                        "declared_mwh": float(quote[index + 1]) * per_day,
                        "traded_mwh": traded[leg]}
    return out


def evaluate(x, unit, dates, low, high):
    """Mean payoff over `dates`, or the failure value if any day does not clear.

    A mean over the days that cleared would rank a candidate by its easiest
    day; the settlement is a day-level object and a quote that breaks one day
    is not a strategy.
    """
    records = [day_record(date, unit, x, low, high) for date in dates]
    cleared = [r for r in records if r["status"] == "cleared"]
    if len(cleared) != len(records):
        return {"status": "partial" if cleared else "failed", "value": -1e6,
                "days": records}
    return {"status": "cleared",
            "value": float(np.mean([r["payoff_cny"] for r in cleared])),
            "days": records}


def task(args):
    """Pool entry point; the arguments are a plain tuple for pickling."""
    x, unit, dates, low, high = args
    return evaluate(x, unit, dates, low, high)


def day_task(args):
    """Pool entry point at day granularity, so one short day cannot idle a worker."""
    date, unit, x, low, high = args
    return day_record(date, unit, x, low, high)
