"""CEM and CMA-ES on the one-dimensional discharge ask.

The family is the M5-C2 scan's: one unit declares `[0.0, 0.4, theta, 0.4]`
unchanged all day, the other three stay truthful. `theta` is the only free
parameter; the driver maps the optimizers' unit cube onto `[0, 1500]`, so
`m5c_optimizers` needs no change. The objective is the participant's settled
payoff, averaged over the fold's training days, with any day that does not
clear scoring `FAILURE_VALUE`.

The optimizers start from a neutral distribution over the whole declared band
rather than from the 400 control, so reaching the peak is a result and not a
seeded prior.

Checkpointing is per generation; an interrupted slot is left in place and the
next invocation refuses to overwrite it.
shortcut: no mid-run resume, a killed pilot restarts; add the optimizer's
distribution state to the checkpoint when the formal budget is authorized.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import m5c_objective as objective
import m5c_optimizers as optimizers

DATES = {"d1": "2021-10-18", "d2": "2021-12-04", "d3": "2021-12-14"}
FOLDS = {"A": (("d1", "d2"), "d3"),
         "B": (("d1", "d3"), "d2"),
         "C": (("d2", "d3"), "d1")}

DISCHARGE_CEILING = 1500.0
FAILURE_VALUE = -1e6
UNIT_START = 0.5
UNIT_SPREAD = 0.3


def quote_for(u):
    """The scan family at `u` in the unit cube."""
    return np.array([0.0, 0.4, float(np.clip(u, 0.0, 1.0)) * DISCHARGE_CEILING, 0.4])


class Batch:
    """One generation's candidates, evaluated day by day on a shared pool."""

    def __init__(self, pool, unit, dates):
        self.pool, self.unit, self.dates = pool, unit, dates
        self.best = None

    def __call__(self, points):
        points = np.atleast_2d(np.asarray(points, float))
        low, high = objective.quote_bounds(self.unit)
        tasks = [(date, self.unit, quote_for(u[0]), low, high)
                 for u in points for date in self.dates]
        flat = self.pool.map(objective.day_task, tasks)
        per_candidate = len(self.dates)
        values = []
        for index, u in enumerate(points):
            days = flat[index * per_candidate:(index + 1) * per_candidate]
            cleared = [r for r in days if r["status"] == "cleared"]
            value = (float(np.mean([r["payoff_cny"] for r in cleared]))
                     if len(cleared) == per_candidate else FAILURE_VALUE)
            values.append(value)
            if self.best is None or value > self.best["value"]:
                self.best = {"u": float(u[0]), "theta": float(quote_for(u[0])[2]),
                             "value": value}
        return np.array(values)


def run_one(pool, unit, fold, kind, generations, population, seed, out_dir):
    training = [DATES[key] for key in FOLDS[fold][0]]
    held_out = DATES[FOLDS[fold][1]]
    slot = out_dir / f"{unit}_{fold}_{kind}_seed{seed}.json"
    if slot.exists():
        done = json.loads(slot.read_text(encoding="utf-8"))
        # A slot is reusable only at the budget it was run under; a pilot slot
        # must not stand in for a formal one. Slots written before the budget
        # was recorded derive it from evaluations / population.
        stored = done.get("generations")
        if stored is None and done.get("population") and done.get("evaluations"):
            stored = done["evaluations"] / done["population"]
        if (done.get("done") and done.get("population") == population
                and stored == generations):
            print(f"{unit} fold {fold} {kind} seed{seed}: reused {slot}", flush=True)
            return done
        raise SystemExit(f"{slot} holds an incomplete or different-budget run; "
                         "move it or use another --out")
    batch = Batch(pool, unit, training)
    history = []

    def checkpoint(entry):
        if batch.best is None:
            return
        history.append(entry)
        slot.write_text(json.dumps({
            "unit": unit, "fold": fold, "kind": kind, "seed": seed,
            "population": population, "generations": generations,
            "training_dates": training,
            "held_out_date": held_out, "done": False, "history": history,
            "best": batch.best}, indent=1), encoding="utf-8")

    began = time.perf_counter()
    if kind == "cem":
        result = optimizers.cem(batch, np.full(1, UNIT_START), np.full(1, UNIT_SPREAD),
                                np.zeros(1), np.ones(1), population=population,
                                generations=generations, seed=seed,
                                callback=checkpoint)
    elif kind == "cmaes":
        result = optimizers.cmaes(batch, UNIT_START, UNIT_SPREAD, np.zeros(1),
                                  np.ones(1), population=population,
                                  generations=generations, seed=seed,
                                  callback=checkpoint)
    else:
        raise ValueError(kind)
    quote = quote_for(batch.best["u"])
    low, high = objective.quote_bounds(unit)
    held = objective.evaluate(quote, unit, [held_out], low, high)
    payload = {"unit": unit, "fold": fold, "kind": kind, "seed": seed,
               "population": population, "generations": generations,
               "training_dates": training,
               "held_out_date": held_out, "done": True, "history": history,
               "best": batch.best, "best_quote": [float(v) for v in quote],
               "best_training_value": batch.best["value"],
               "evaluations": result["evaluations"],
               "training_seconds": round(time.perf_counter() - began, 1),
               "held_out": held}
    slot.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"{unit} fold {fold} {kind} seed{seed}: theta {batch.best['theta']:.1f} "
          f"training {batch.best['value']:.1f} held-out "
          f"{held.get('value')} ({payload['training_seconds']:.0f}s)", flush=True)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c3/opt1d")
    parser.add_argument("--stage", default="pilot", choices=("pilot", "formal"))
    parser.add_argument("--units", default="ESS17,ESS9")
    parser.add_argument("--folds", default="A")
    parser.add_argument("--kinds", default="cem,cmaes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    population, generations = ((16, 20) if args.stage == "pilot" else (32, 50))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for unit in [u for u in args.units.split(",") if u]:
            for fold in [f for f in args.folds.split(",") if f]:
                for kind in [k for k in args.kinds.split(",") if k]:
                    run_one(pool, unit, fold, kind, generations, population,
                            args.seed, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
