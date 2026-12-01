"""Three-fold leave-one-day-out quote optimization against the v8 settlement.

One participant's four-entry quote is optimized on two days and evaluated on
the third, once with CEM and once with CMA-ES. The parameter space is the unit
cube, mapped linearly onto the executable box; the optimizers therefore see an
isotropic problem, and the quote a candidate stands for is reported only after
the map and the rule's ordering projection.

Controls: the truthful vector and four fixed discharge asks. The fixed levels
are the ones M3 and M5-A measured, so an optimizer result that does not beat a
fixed level is visible as such.

Each run is checkpointed per generation under `--out`, so an interrupted run
resumes from the last completed generation instead of restarting.

Read-only with respect to every frozen artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import m5c_objective as objective
import m5c_optimizers as optimizers

#: The three days, chosen by the truthful LMP record before any optimization:
#: high-price (10-18), mid-price with the only positive fleet day (12-04),
#: low-price with 50 clamped periods (12-14).
DATES = {"d1": "2021-10-18", "d2": "2021-12-04", "d3": "2021-12-14"}
FOLDS = {"A": (("d1", "d2"), "d3"),
         "B": (("d1", "d3"), "d2"),
         "C": (("d2", "d3"), "d1")}

CONFIG = {
    "population": 32,
    "primary_generations": 12,
    "check_generations": 5,
    "primary_unit": "ESS17",
    "check_unit": "ESS9",
    "seed": 0,
    "recheck_seed": 7,
    "recheck_generations": 6,
    "recheck_fold": "A",
    "fixed_discharge_asks": (200.0, 300.0, 400.0, 500.0, 600.0, 700.0),
    # Each worker imports pandapower and gurobipy, so the pool is bounded by
    # the machine's commit limit, not by its core count: 24 workers exhausted
    # it and died at import.
    "workers": 16,
    "start": (0.05, 0.8, 0.25, 0.8),
    "start_spread": 0.15,
}


#: A candidate whose declared quote the clearing cannot price is ranked below
#: every cleared one rather than dropped or averaged over its remaining days.
FAILURE_VALUE = -1e6


class Batch:
    """One generation's candidates, evaluated day by day on the shared pool."""

    def __init__(self, pool, unit, dates):
        self.pool, self.unit, self.dates = pool, unit, dates
        self.records = []

    def __call__(self, points):
        points = np.atleast_2d(np.asarray(points, float))
        low, high = objective.quote_bounds(self.unit)
        tasks = [(date, self.unit, low + u * (high - low), low, high)
                 for u in points for date in self.dates]
        flat = self.pool.map(objective.day_task, tasks)
        per_candidate = len(self.dates)
        values, grouped = [], []
        for index, u in enumerate(points):
            days = flat[index * per_candidate:(index + 1) * per_candidate]
            cleared = [r for r in days if r["status"] == "cleared"]
            # A candidate that fails any training day carries the failure: a
            # mean over the days that happened to clear would rank it by the
            # clearest day alone and let a broken quote win.
            values.append(float(np.mean([r["payoff_cny"] for r in cleared]))
                          if len(cleared) == per_candidate else FAILURE_VALUE)
            grouped.append({"u": [float(v) for v in u],
                            "quote": [float(v) for v in objective.to_quote(
                                low + u * (high - low), low, high)],
                            "value": values[-1], "days": days})
        self.records.append(grouped)
        return np.array(values)


def summarize(records):
    """Every candidate ever evaluated, deduplicated by its quote, best first."""
    seen = {}
    for generation in records:
        for row in generation:
            key = tuple(round(v, 6) for v in row["quote"])
            seen[key] = row
    return sorted(seen.values(), key=lambda row: -row["value"])


def run_one(pool, unit, fold, kind, generations, seed, out_dir, tag=""):
    training = [DATES[key] for key in FOLDS[fold][0]]
    held_out = DATES[FOLDS[fold][1]]
    slot = out_dir / f"{unit}_{fold}_{kind}_seed{seed}{tag}.json"
    if slot.exists():
        done = json.loads(slot.read_text(encoding="utf-8"))
        if "best_quote" in done:
            print(f"{unit} fold {fold} {kind} seed{seed}: reused {slot}",
                  flush=True)
            return done
    batch = Batch(pool, unit, training)
    history = []

    def checkpoint(entry):
        entry = dict(entry)
        entry["generation"] = len(history)
        history.append(entry)
        slot.write_text(json.dumps({"unit": unit, "fold": fold, "kind": kind,
                                    "seed": seed,
                                    "training_dates": training,
                                    "held_out_date": held_out,
                                    "config": CONFIG,
                                    "history": history}, indent=1),
                        encoding="utf-8")

    start = np.array(CONFIG["start"])
    spread = CONFIG["start_spread"]
    began = time.perf_counter()
    if kind == "cem":
        result = optimizers.cem(batch, start, np.full(4, spread), np.zeros(4),
                                np.ones(4), population=CONFIG["population"],
                                generations=generations, seed=seed,
                                callback=checkpoint)
    elif kind == "cmaes":
        result = optimizers.cmaes(batch, start, spread, np.zeros(4), np.ones(4),
                                  population=CONFIG["population"],
                                  generations=generations, seed=seed,
                                  callback=checkpoint)
    else:
        raise ValueError(kind)
    low, high = objective.quote_bounds(unit)
    held = objective.evaluate(low + result["best_x"] * (high - low), unit,
                              [held_out], low, high)
    repeat = objective.evaluate(low + result["best_x"] * (high - low), unit,
                                [held_out], low, high)
    payload = {"unit": unit, "fold": fold, "kind": kind, "seed": seed,
               "training_dates": training, "held_out_date": held_out,
               "config": CONFIG, "history": history,
               "best_quote": [float(v) for v in objective.to_quote(
                   low + result["best_x"] * (high - low), low, high)],
               "best_training_value": result["best_value"],
               "evaluations": result["evaluations"],
               "training_seconds": round(time.perf_counter() - began, 1),
               "held_out": held,
               "held_out_repeat_value": repeat.get("value"),
               "candidates": summarize(batch.records)}
    slot.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"{unit} fold {fold} {kind} seed{seed}: best {result['best_value']:.1f} "
          f"held-out {held.get('value'):.1f} quote "
          f"{[round(v, 1) for v in payload['best_quote']]} "
          f"({payload['training_seconds']:.0f}s)", flush=True)
    return payload


def controls(pool, unit):
    """Truthful and the four fixed discharge asks, on every measured day."""
    low, high = objective.quote_bounds(unit)
    arms = [("truthful", np.array([0.0, 0.4, 0.0, 0.4]))]
    arms += [(f"ask{int(ask)}", np.array([0.0, 0.4, ask, 0.4]))
             for ask in CONFIG["fixed_discharge_asks"]]
    dates = list(DATES.values())
    tasks = [(date, unit, quote, low, high) for _, quote in arms
             for date in dates]
    flat = pool.map(objective.day_task, tasks)
    rows = []
    for index, (name, quote) in enumerate(arms):
        days = flat[index * len(dates):(index + 1) * len(dates)]
        cleared = [r for r in days if r["status"] == "cleared"]
        value = (float(np.mean([r["payoff_cny"] for r in cleared]))
                 if len(cleared) == len(dates) else FAILURE_VALUE)
        rows.append({"unit": unit, "arm": name, "quote": [float(v) for v in quote],
                     "value": value, "days": days})
        print(f"control {unit} {name}: {value:.1f}", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c")
    parser.add_argument("--stage", default="all",
                        choices=("controls", "primary", "check", "recheck", "all"))
    parser.add_argument("--workers", type=int, default=CONFIG["workers"])
    args = parser.parse_args(argv)
    CONFIG["workers"] = args.workers
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    primary, check = CONFIG["primary_unit"], CONFIG["check_unit"]
    payload = {"config": CONFIG, "dates": DATES, "folds": FOLDS}

    with Pool(CONFIG["workers"]) as pool:
        if args.stage in ("controls", "all"):
            payload["controls"] = [row for unit in (primary, check)
                                   for row in controls(pool, unit)]
            (out_dir / "controls.json").write_text(
                json.dumps(payload["controls"], indent=1), encoding="utf-8")
        if args.stage in ("primary", "all"):
            payload["primary"] = [
                run_one(pool, primary, fold, kind,
                        CONFIG["primary_generations"], CONFIG["seed"], out_dir)
                for fold in FOLDS for kind in ("cem", "cmaes")]
        if args.stage in ("check", "all"):
            payload["check"] = [
                run_one(pool, check, fold, kind,
                        CONFIG["check_generations"], CONFIG["seed"], out_dir)
                for fold in FOLDS for kind in ("cem", "cmaes")]
        if args.stage in ("recheck", "all"):
            payload["recheck"] = [
                run_one(pool, primary, CONFIG["recheck_fold"], kind,
                        CONFIG["recheck_generations"], CONFIG["recheck_seed"],
                        out_dir, tag=f"_recheck")
                for kind in ("cem", "cmaes")]
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=1),
                                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
