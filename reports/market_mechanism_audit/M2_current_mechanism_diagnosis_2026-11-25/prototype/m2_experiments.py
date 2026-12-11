"""The four diagnostic experiments the M2 audit runs offline.

A: one entry of one unit's declaration moves, the other three entries and the
   other three units stay truthful.
B: causal price-following schedules over the v5 box.
C: the declarations compared against each other on settlement profit.
D: the same deviation applied by one unit and by all four.

All of them clear the training protocol's own windows: 24 blocks, 4 committed
periods, 20-period window, terminal SOC free, settlement at the conditional
solve's bus LMP. Nothing here trains and nothing writes a run artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from m2_window_replica import (N_BLOCKS, NAMES, PRICE_REF_CNY_MWH, TRUTHFUL,
                               load_pair, run_day)

#: Quote order and upper bound, as `rl_spec_v7.ACTION_STORAGE_QUOTE_V5` and
#: `da_quote_map_v5.ACTION_BOX_HIGH` declare them.
ENTRIES = ("charge_price", "charge_quantity", "discharge_price", "discharge_quantity")
HIGH = np.array([150.0, 0.4, 300.0, 0.4])
#: Price states a causal arm branches on, so every branch is checked.
PROBE_PRICES = (0.10, 1.00, 1.40)


def rule_violations(declare):
    """Every declaration an arm can post, checked against `附件六 第六节`.

    Single segment: the first starts at 0 (nothing is posted before it), the
    last endpoint equals the rated capability, the discharge's minimum price
    exceeds the charge's maximum, and both prices stay inside the box the
    learner can express. The box's own limits are checked too, because a
    declaration outside it is not one the training environment can produce.
    """
    problems = []
    for block in range(N_BLOCKS):
        for level in PROBE_PRICES:
            state = {"soc": {}, "last_lmp_norm": level,
                     "avg_lmp_hist_norm": level, "block": block}
            for name, vector in declare(block, state).items():
                cp, cq, dp, dq = (float(v) for v in vector)
                if not (0.0 <= cp <= HIGH[0]):
                    problems.append((block, level, name, "charge price outside the box"))
                if not (0.0 <= dp <= HIGH[2]):
                    problems.append((block, level, name, "discharge price outside the box"))
                if cq != 0.4 or dq != 0.4:
                    problems.append((block, level, name, "last endpoint is not the rating"))
                if not dp > cp:
                    problems.append((block, level, name, "discharge price not above charge price"))
    return problems


def constant(quotes_by_unit):
    """Every block declares the same vector for the units named."""
    def declare(block, state):
        return {nm: np.asarray(quotes_by_unit.get(nm, TRUTHFUL), float)
                for nm in NAMES}
    return declare


def legal_constant(*, charge_price, discharge_price, quantity=0.4):
    """One rule-legal single-segment curve, declared every block.

    附件六 第六节: first segment starts at 0, last endpoint equals the rated
    capability (0.4 MW), charge price non-increasing and discharge price
    non-decreasing along the curve are vacuous for one segment, and the
    discharge's minimum price must exceed the charge's maximum price.
    """
    if not discharge_price > charge_price:
        raise ValueError("a legal curve needs discharge_price > charge_price")
    vector = np.array([charge_price, quantity, discharge_price, quantity])

    def declare(block, state):
        return {nm: vector.copy() for nm in NAMES}
    return declare


def charge_bid(*, threshold, willingness=100.0, discharge_price=150.0,
               quantity=0.4):
    """Legal price-only arm: raise the charge-leg valuation only when cheap.

    Both legs stay open at the rated quantity, so the only lever is the declared
    value of charging. A value of 100 equals the wear cost, which makes a
    charge leg free in the clearing objective; `discharge_price` stays at 150 so
    the arm still sells (offer 250) and `discharge_price > charge_price` holds.
    """
    def declare(block, state):
        observed = state["last_lmp_norm"] * PRICE_REF_CNY_MWH
        cp = willingness if observed <= threshold else 0.0
        vector = np.array([cp, quantity, discharge_price, quantity])
        return {nm: vector.copy() for nm in NAMES}
    return declare


def refuse_below(*, threshold, dear_price=300.0, cheap_price=150.0,
                 quantity=0.4):
    """Legal price-only withholding: offer dear until the observed price clears.

    The quantity stays at the rating, so the unit never withdraws capacity; it
    only raises its ask. `cheap_price` stays legal against a zero charge price.
    """
    def declare(block, state):
        observed = state["last_lmp_norm"] * PRICE_REF_CNY_MWH
        dp = dear_price if observed < threshold else cheap_price
        vector = np.array([0.0, quantity, dp, quantity])
        return {nm: vector.copy() for nm in NAMES}
    return declare


def withhold_quantity(*, discharge_above, quantity=0.4):
    """Rule-illegal probe: post zero quantity instead of a dearer price.

    A zero last endpoint is not a legal curve (`附件六 第六节`: the last endpoint
    equals the rated capability), so this arm is run only to show what the
    quantity channel adds. Its result is an upper bound, never a conclusion.
    """
    def declare(block, state):
        observed = state["last_lmp_norm"] * PRICE_REF_CNY_MWH
        dp = discharge_above if observed >= discharge_above else 0.0
        q = 0.0 if observed >= discharge_above else quantity
        return {nm: np.array([0.0, quantity, dp, q]) for nm in NAMES}
    return declare


def hindsight(pair, *, blocks=6):
    """Perfect-foresight legal curve: dear ask in the dearest blocks only.

    An upper bound on any price-aware rule, not an implementable strategy: it
    ranks the day's blocks by the paired external price the policy never sees.
    """
    prices = np.asarray(pair["external_price"], float)
    order = np.argsort(prices)
    cheap = set(int(t // 4) for t in order[:blocks * 4])
    dear = set(int(t // 4) for t in order[-blocks * 4:])

    def declare(block, state):
        if block in dear:
            vector = np.array([0.0, 0.4, 150.0, 0.4])
        elif block in cheap:
            vector = np.array([150.0, 0.4, 300.0, 0.4])
        else:
            vector = np.array([0.0, 0.4, 300.0, 0.4])
        return {nm: vector.copy() for nm in NAMES}
    return declare


def run(pairs, declare):
    return run_per_pair(pairs, lambda pair: declare)


def run_per_pair(pairs, factory):
    days = []
    for pair in pairs:
        day = run_day(pair, factory(pair))
        print(f"{day['pair']} fleet={day['fleet']} failure={day['failure']}",
              flush=True)
        days.append(day)
    fleet = [d["fleet"] for d in days if d["fleet"] is not None]
    return {"days": days,
            "mean_fleet": float(np.mean(fleet)) if fleet else None,
            "per_unit": {nm: float(np.mean([d["payoff"][nm] for d in days
                                            if d["payoff"] is not None]))
                         for nm in NAMES} if fleet else None}


def _report(truthful, result, **row):
    """Deltas over the days both arms cleared.

    Averaging each arm over its own surviving days would compare two different
    day sets when one clear fails, so the comparison is paired day by day and
    every unpaired day is listed rather than silently dropped.
    """
    base = {d["pair"]: d for d in truthful["days"]}
    arm = {d["pair"]: d for d in result["days"]}
    paired = [p for p in base
              if p in arm and base[p]["fleet"] is not None
              and arm[p]["fleet"] is not None]
    unpaired = [{"pair": p, "truthful": base[p]["failure"],
                 "arm": arm.get(p, {}).get("failure", "missing")}
                for p in base if p not in paired]
    row["n_days"] = len(paired)
    row["unpaired"] = unpaired
    row["per_day_delta"] = {p: arm[p]["fleet"] - base[p]["fleet"] for p in paired}
    row["ledger"] = {p: arm[p]["ledger"] for p in paired}
    row["mean_fleet"] = float(np.mean([arm[p]["fleet"] for p in paired])) if paired else None
    row["delta_fleet"] = float(np.mean(list(row["per_day_delta"].values()))) if paired else None
    row["per_unit"] = ({nm: float(np.mean([arm[p]["payoff"][nm] for p in paired]))
                        for nm in NAMES} if paired else None)
    if paired:
        row["delta_per_unit"] = {
            nm: float(np.mean([arm[p]["payoff"][nm] - base[p]["payoff"][nm]
                               for p in paired])) for nm in NAMES}
    return row


def experiment_a(pairs, unit="ESS17"):
    """One entry at a time. Everything else stays at the truthful vector."""
    truthful = run(pairs, constant({}))
    rows = []
    for index, entry in enumerate(ENTRIES):
        high = HIGH[index]
        values = [0.0, 0.25 * high, 0.5 * high, high]
        for value in values:
            if value == TRUTHFUL[index]:
                continue
            vector = TRUTHFUL.astype(float).copy()
            vector[index] = value
            result = run(pairs, constant({unit: vector}))
            rows.append(_report(truthful, result, unit=unit, entry=entry,
                                value=float(value), quote=vector.tolist()))
    return {"truthful": {"mean_fleet": truthful["mean_fleet"],
                         "per_unit": truthful["per_unit"],
                         "per_day": [d["fleet"] for d in truthful["days"]],
                         "ledger": {d["pair"]: d["ledger"] for d in truthful["days"]}},
            "rows": rows}


def experiment_b(pairs):
    """Legal-curve search: the declared price is the only lever.

    Every arm but the last keeps both quantity entries at the rating and every
    charge price below its discharge price, so each declared day is a legal
    single-segment pair (`附件六 第六节`). `withhold_quantity` is the labelled
    illegal probe.
    """
    truthful = run(pairs, constant({}))
    rows = []

    def record(name, result, declare, legal=True, **label):
        problems = rule_violations(declare)
        if legal and problems:
            raise SystemExit(f"{name} declares an illegal curve: {problems[:3]}")
        rows.append(_report(truthful, result, family=name, rule_legal=legal,
                            rule_violations=len(problems), **label))

    def arm(name, declare, legal=True, **label):
        record(name, run(pairs, declare), declare, legal, **label)

    arm("legal_constant", legal_constant(charge_price=0.0, discharge_price=150.0),
        charge_price=0.0, discharge_price=150.0)
    arm("charge_bid", charge_bid(threshold=150.0), threshold=150.0)
    for threshold in (150.0, 300.0):
        arm("refuse_below", refuse_below(threshold=threshold), threshold=threshold)
    # Legality is day-independent, so one day's declaration is checked.
    record("hindsight",
           run_per_pair(pairs, lambda pair: hindsight(pair, blocks=6)),
           hindsight(pairs[0], blocks=6), blocks=6)
    arm("withhold_quantity", withhold_quantity(discharge_above=300.0), legal=False)
    return {"truthful": {"mean_fleet": truthful["mean_fleet"],
                         "per_unit": truthful["per_unit"],
                         "per_day": [d["fleet"] for d in truthful["days"]],
                         "ledger": {d["pair"]: d["ledger"] for d in truthful["days"]}},
            "rows": rows}


def experiment_d(pairs, vector=None):
    """The same deviation applied by each unit alone, and then by all four.

    Each `single` arm measures one unit's own-action gain with the other three
    truthful, which is what a Nash test needs; the rivals' per-unit deltas in
    the same arm are the coupling measurement. `all_four` is the coordinated
    arm, not obtainable by any single unit.
    """
    vector = TRUTHFUL.astype(float) if vector is None else np.asarray(vector, float)
    truthful = run(pairs, constant({}))
    rows = []
    for unit in NAMES:
        rows.append(_report(truthful, run(pairs, constant({unit: vector})),
                            family="single", unit=unit))
    rows.append(_report(truthful,
                        run(pairs, constant({nm: vector for nm in NAMES})),
                        family="all_four"))
    return {"vector": vector.tolist(),
            "truthful": {"mean_fleet": truthful["mean_fleet"],
                         "per_unit": truthful["per_unit"],
                         "per_day": [d["fleet"] for d in truthful["days"]],
                         "ledger": {d["pair"]: d["ledger"] for d in truthful["days"]}},
            "rows": rows,
            "own_gains": {row["unit"]: row["delta_per_unit"][row["unit"]]
                          for row in rows if row["family"] == "single"}}


def experiment_e(pairs, vector=None, unit="ESS17"):
    """One deviation against truthful over a wider day sample than A and D.

    Two arms only, so the per-day spread of the deviation can be read over more
    validation days than the mechanism measurements above use.
    """
    vector = TRUTHFUL.astype(float) if vector is None else np.asarray(vector, float)
    truthful = run(pairs, constant({}))
    arm = run(pairs, constant({unit: vector}))
    return {"vector": vector.tolist(), "unit": unit,
            "truthful": {"mean_fleet": truthful["mean_fleet"],
                         "per_unit": truthful["per_unit"],
                         "per_day": [d["fleet"] for d in truthful["days"]],
                         "ledger": {d["pair"]: d["ledger"] for d in truthful["days"]}},
            "arm": _report(truthful, arm, family="single", unit=unit)}


LABELS = ("family", "unit", "entry", "value", "charge_price", "discharge_price",
          "threshold", "blocks", "rule_legal")


def compare(paths):
    """Rank every arm recorded so far on the same settlement ledger.

    Experiment C is a comparison, not a re-run: the arms are the ones the other
    files already cleared, and the candidate's own number comes from its
    recorded `eval_history.json`.
    """
    arms = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            label = {key: row[key] for key in LABELS if key in row}
            arms.append({"source": Path(path).name, **label,
                         "delta_fleet": row.get("delta_fleet"),
                         "delta_per_unit": row.get("delta_per_unit"),
                         "n_days": row.get("n_days"),
                         "unpaired": row.get("unpaired")})
    ranked = sorted(arms, key=lambda r: (r["delta_fleet"] is None,
                                         -(r["delta_fleet"] or 0.0)))
    return {"arms": ranked,
            "best": ranked[0] if ranked else None,
            "positive": [r for r in ranked if r["delta_fleet"] and r["delta_fleet"] > 0],
            "illegal_positive": [r for r in ranked
                                 if r["delta_fleet"] and r["delta_fleet"] > 0
                                 and r.get("rule_legal") is False]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=("a", "b", "c", "d", "e"))
    parser.add_argument("--days", default="2021-12-04,2021-10-18")
    parser.add_argument("--unit", default="ESS17")
    parser.add_argument("--vector", default=None,
                        help="four comma-separated entries, for experiment d")
    parser.add_argument("--inputs", default="",
                        help="comma-separated JSON files, for experiment c")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.experiment == "c":
        payload = compare([p for p in args.inputs.split(",") if p])
        Path(args.out).write_text(json.dumps(payload, indent=1, allow_nan=False),
                                  encoding="utf-8")
        for row in payload["arms"]:
            print(round(row["delta_fleet"] or 0.0, 3), row["source"],
                  {k: v for k, v in row.items()
                   if k in LABELS and k != "rule_legal"} or "", flush=True)
        return 0
    pairs = [load_pair(date) for date in args.days.split(",")]
    vector = None if args.vector is None else [float(v) for v in args.vector.split(",")]
    if args.experiment == "a":
        payload = experiment_a(pairs)
    elif args.experiment == "b":
        payload = experiment_b(pairs)
    elif args.experiment == "e":
        payload = experiment_e(pairs, vector=vector, unit=args.unit)
    else:
        payload = experiment_d(pairs, vector=vector)
    payload["dates"] = args.days
    Path(args.out).write_text(json.dumps(payload, indent=1, allow_nan=False),
                              encoding="utf-8")
    print(json.dumps(payload, indent=1)[:4000])


if __name__ == "__main__":
    main()
