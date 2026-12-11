"""V8 settlement: the rule's price limits applied to the settlement ledger.

The clearing returns marginal duals. The rule's two price controls are limits
on *settlement* prices, and both act after clearing:

* `第一百七十七条（一）` -- every node's settlement price is clamped to
  `[200, 1500]` CNY/MWh (`附件 运行参数建议值` item 6).
* `第一百七十七条（二）` -- when the unified settlement point price's 96-point
  arithmetic mean is outside `[234.6, 547.4]` (item 7), the extremes are
  replaced, rolling, until the mean crosses the bound; the replacement value is
  then solved so the mean equals the bound exactly, and the replaced periods'
  nodal prices are scaled by the same ratio.

What the unified settlement point price is here: the generation-side weighted
average of the participating generators' nodal prices, weighted by cleared
output (`第七条`-style definition: 日前按出清电量加权, 实时按实际上网电量加权).
In this library the generation side is the three real-power generators
(PV21, PV23, WIND30); the four grid-side storage units are excluded because
their classification as `发电侧主体` is not established for this project
(USER DECISION, see `reports/v8/M4_model_fidelity.md`). A period whose
generation weight is zero falls back to the load-weighted nodal mean and is
flagged `PROJECT_ASSUMPTION`, never reported as the rule's own definition.

The order of the two controls follows the clause order: nodal clamp first, then
the unified series is computed from the clamped nodal prices, then the
secondary limit, then the proportional nodal adjustment.

Known limits, stated rather than hidden:

* The clearing here is a day of rolling four-period commitments, not one
  day-ahead solve, so the "96 points" are the concatenated committed periods.
  That is the closest object this environment has to a day-ahead series.
* The extraction of V2.2 lost the formulas of 附件二's steps 2-7; the loop
  below implements the clause's prose. Its two readings that the prose leaves
  open -- every replaced point takes the final substitute value, and the nodal
  ratio is per-period `adjusted/original` -- are declared in the report.
* A period whose original unified price is zero has no ratio; it is left
  unadjusted and counted.
"""

from __future__ import annotations

import numpy as np

NODAL_LOW = 200.0
NODAL_HIGH = 1500.0
SECONDARY_LOW = 234.6
SECONDARY_HIGH = 547.4
#: A declaration is a single-segment curve, so the rule's ordering only has a
#: meaning when both legs carry a non-zero price.
ORDERING_EPS = 0.01


def generation_side_names(day):
    """Generators that can inject real power; reactive-only assets excluded."""
    return tuple(g.name for g in day.generators
                 if float(np.max(g.available_mw)) > 0.0)


def unified_settlement_price(day, lmp, generation):
    """The generation-weighted series, and the periods that fell back.

    `fallback` marks periods with no generation-side output, where the series
    is the load-weighted nodal mean -- a project assumption, not the rule's
    object. A period with neither generation nor load holds the previous
    non-empty value so the 96-point mean stays defined.
    """
    lmp = np.asarray(lmp, dtype=float)
    periods = day.periods
    weight = np.zeros(periods)
    price_sum = np.zeros(periods)
    for generator in day.generators:
        if generator.name not in generation_side_names(day):
            continue
        output = np.maximum(np.asarray(generation[generator.name], float), 0.0)
        weight += output
        price_sum += output * lmp[:, generator.bus]
    load = np.asarray(day.active_load_mw, dtype=float).sum(axis=1)
    load_price = (lmp * np.asarray(day.active_load_mw, dtype=float)).sum(axis=1)
    series = np.zeros(periods)
    produced = weight > 0.0
    series[produced] = price_sum[produced] / weight[produced]
    fallback = ~produced
    with_load = fallback & (load > 0.0)
    series[with_load] = load_price[with_load] / load[with_load]
    empty = fallback & ~with_load
    if empty.any():
        known = np.flatnonzero(~empty)
        if known.size == 0:
            raise ValueError("no period carries generation or load; the "
                             "unified settlement point price is undefined")
        for period in np.flatnonzero(empty):
            earlier = known[known < period]
            series[period] = series[earlier[-1] if earlier.size else known[0]]
    return series, fallback, weight


def secondary_limited(series, *, low=SECONDARY_LOW, high=SECONDARY_HIGH):
    """Hold the 96-point mean inside the secondary band by replacing extremes.

    The replaced set is replaced by one common value, which is what the clause's
    "相关极值的替代值" names; the value is solved so the mean equals the bound
    it crossed.
    """
    original = np.asarray(series, dtype=float)
    n = original.size
    mean = float(original.mean())
    if mean > high:
        direction, target = "down", high
    elif mean < low:
        direction, target = "up", low
    else:
        return original.copy(), {"triggered": False, "direction": None,
                                 "target": None, "replaced_periods": [],
                                 "replaced_count": 0, "hitting_value": None,
                                 "mean_before": mean, "mean_after": mean,
                                 "status": "inside_band"}
    distinct = np.unique(original)
    if distinct.size < 2:
        # Every point is the same extreme, so the replacement process has no
        # second value to step to; setting them all to the bound is its limit.
        adjusted = np.full(n, target, dtype=float)
        return adjusted, {"triggered": True, "direction": direction,
                          "target": target,
                          "replaced_periods": list(range(n)),
                          "replaced_count": n, "hitting_value": float(target),
                          "mean_before": mean, "mean_after": float(target),
                          "status": "constant_series"}
    levels = distinct[::-1] if direction == "down" else distinct
    replaced = np.zeros(n, dtype=bool)
    for level_index in range(1, levels.size):
        replaced |= original == levels[level_index - 1]
        trial = original.copy()
        trial[replaced] = levels[level_index]
        trial_mean = float(trial.mean())
        crossed = (trial_mean <= target if direction == "down"
                   else trial_mean >= target)
        if crossed:
            # The mean with the substitutes sits on the crossed side of the
            # bound, so the bound's own value lies between this level and the
            # extreme it replaced: one linear solve gives the hitting value.
            hitting = (n * target - float(original[~replaced].sum())) \
                / float(replaced.sum())
            adjusted = original.copy()
            adjusted[replaced] = hitting
            return adjusted, {
                "triggered": True, "direction": direction, "target": target,
                "replaced_periods": [int(i) for i in np.flatnonzero(replaced)],
                "replaced_count": int(replaced.sum()),
                "hitting_value": float(hitting),
                "mean_before": mean,
                "mean_after": float(adjusted.mean()),
                "status": "replaced"}
    # The series' own extreme is on the far side of the bound, so no sequence of
    # replacements can cross it; the substitute-value step then applies to every
    # point and puts the whole day on the bound. This is the process' limit,
    # not an extra rule.
    adjusted = np.full(n, target, dtype=float)
    return adjusted, {"triggered": True, "direction": direction,
                      "target": target,
                      "replaced_periods": list(range(n)),
                      "replaced_count": n, "hitting_value": float(target),
                      "mean_before": mean, "mean_after": float(target),
                      "status": "all_replaced"}


def settlement_prices_v8(day, *, lmp, generation):
    """Clamped nodal prices, the unified series, and the secondary adjustment."""
    raw = np.asarray(lmp, dtype=float)
    nodal = np.clip(raw, NODAL_LOW, NODAL_HIGH)
    unified, fallback, weight = unified_settlement_price(day, nodal, generation)
    adjusted, info = secondary_limited(unified)
    ratio = np.ones_like(unified)
    moved = adjusted != unified
    nonzero = moved & (unified != 0.0)
    ratio[nonzero] = adjusted[nonzero] / unified[nonzero]
    zero_moved = moved & (unified == 0.0)
    info["zero_price_periods"] = [int(i) for i in np.flatnonzero(zero_moved)]
    nodal_post = nodal * ratio[:, None]
    return {
        "nodal_raw": raw,
        "nodal": nodal,
        "nodal_post": nodal_post,
        "unified": unified,
        "unified_adjusted": adjusted,
        "ratio": ratio,
        "generation_weight": weight,
        "fallback_periods": [int(i) for i in np.flatnonzero(fallback)],
        "nodal_low_periods": int((raw < NODAL_LOW).sum()),
        "nodal_high_periods": int((raw > NODAL_HIGH).sum()),
        "secondary": info,
    }


def settle_day_v8(day, *, lmp, generation, charge, discharge, energy, pcc_mw,
                  inventory_price_cny_mwh):
    """A day's ledger on the settlement prices the rule produces.

    `charge`, `discharge` and `energy` are each a name -> period-array mapping.
    Load-side participants settle at the unified settlement point price; the
    generation side, storage included, at its own (adjusted) nodal price. The
    gateway's purchase is the cleared `pcc_mw` at the external price.
    """
    from local_da_accounting import unit_cash

    prices = settlement_prices_v8(day, lmp=lmp, generation=generation)
    nodal = np.asarray(prices["nodal_post"], dtype=float)
    unified = np.asarray(prices["unified_adjusted"], dtype=float)
    dt = day.dt_hours
    units = {}
    for unit in day.storage:
        units[unit.name] = unit_cash(
            day, unit, charge=np.asarray(charge[unit.name], float),
            discharge=np.asarray(discharge[unit.name], float),
            price=nodal[:, unit.bus],
            energy=np.asarray(energy[unit.name], float),
            inventory_price_cny_mwh=inventory_price_cny_mwh)
    generators = {}
    for generator in day.generators:
        output = np.asarray(generation[generator.name], dtype=float)
        generators[generator.name] = {
            "revenue_cny": float(np.dot(nodal[:, generator.bus], output) * dt),
            "curtailment_mwh": float(
                (np.asarray(generator.available_mw, float) - output).sum() * dt)}
    load = np.asarray(day.active_load_mw, dtype=float).sum(axis=1)
    consumer = float(np.dot(unified, load) * dt)
    external = float(np.dot(day.external_price_cny_mwh,
                            np.asarray(pcc_mw, dtype=float)) * dt)
    ess_cash = sum(unit["net_cash_cny"] for unit in units.values())
    generator_cash = sum(unit["revenue_cny"] for unit in generators.values())
    operator = consumer - ess_cash - generator_cash - external
    return {"prices": prices, "units": units, "generators": generators,
            "consumer_payment_cny": consumer,
            "external_net_payment_cny": external,
            "generator_payment_cny": generator_cash,
            "ess_net_payment_cny": ess_cash,
            "operator_residual_cny": operator,
            "cash_closure_residual_cny": consumer - ess_cash
            - generator_cash - external - operator,
            "ess_payoff_cny": sum(unit["economic_payoff_cny"]
                                 for unit in units.values())}


def settle_blocks_v8(day, *, lmp, generation, charge, discharge, energy,
                     pcc_mw, inventory_price_cny_mwh, block_periods):
    """The day ledger plus its block decomposition on the same prices.

    `block_periods` partitions the concatenated committed periods in order.
    Each block's cash uses `unit_cash` without inventory; the last block
    carries the day's inventory change, because that change is a day-end
    quantity and not attributable to earlier blocks. The block economic
    payoffs therefore sum to the day's `economic_payoff_cny`.
    """
    from local_da_accounting import unit_cash

    ledger = settle_day_v8(
        day, lmp=lmp, generation=generation, charge=charge,
        discharge=discharge, energy=energy, pcc_mw=pcc_mw,
        inventory_price_cny_mwh=inventory_price_cny_mwh)
    nodal = np.asarray(ledger["prices"]["nodal_post"], dtype=float)
    starts = np.cumsum([0] + list(block_periods))[:-1]
    blocks = []
    for start, count in zip(starts, block_periods):
        stop = int(start + count)
        units = {}
        for unit in day.storage:
            units[unit.name] = unit_cash(
                day, unit,
                charge=np.asarray(charge[unit.name], float)[start:stop],
                discharge=np.asarray(discharge[unit.name], float)[start:stop],
                price=nodal[start:stop, unit.bus])
        blocks.append({"start": int(start), "periods": int(count),
                       "units": units})
    for unit in day.storage:
        name = unit.name
        final = blocks[-1]["units"][name]
        final["inventory_change_mwh"] = ledger["units"][name]["inventory_change_mwh"]
        final["inventory_value_cny"] = ledger["units"][name]["inventory_value_cny"]
        final["economic_payoff_cny"] += final["inventory_value_cny"]
    return {"prices": ledger["prices"], "units": ledger["units"],
            "blocks": blocks,
            "settlement_cash_profit_cny": sum(
                row["net_cash_cny"] for row in ledger["units"].values()),
            "degradation_cny": sum(
                row["degradation_cny"] for row in ledger["units"].values()),
            "terminal_inventory_value_cny": sum(
                row["inventory_value_cny"] for row in ledger["units"].values()),
            "economic_payoff_cny": ledger["ess_payoff_cny"]}


def legal_quote_order(quotes):
    """Project one four-entry quote onto the rule's ordering, if both legs price.

    `附件六 说明 3` requires `min(discharge) > max(charge)`. A closed leg posts
    price 0 with full quantity, so the model's truthful vector is outside that
    region by construction; the projection therefore only acts when both legs
    carry a positive price and otherwise leaves the vector untouched.
    """
    out = np.array(quotes, dtype=float, copy=True)
    if out[0] > 0.0 and out[2] > 0.0 and out[2] <= out[0]:
        out[2] = out[0] + ORDERING_EPS
    return out
