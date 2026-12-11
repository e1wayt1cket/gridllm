"""Paired B0-B3 evaluation on the rolling-window market.

All four arms face the same days, the same fresh 0.5 state and the same solver
settings, and are scored by the day's own settled fleet payoff. The rolling
window is the mechanism the policy actually faces; the whole-day
`counterfactual_eval` clear is a different protocol and is not mixed in here
(see `reports/v8/D_direct_matd3_design.md`).

| arm | quotes |
| --- | --- |
| B0 truthful | `(0, 0.4, 0, 0.4)` |
| B1 fixed 375 | `(375, 0.4, 375, 0.4)` |
| B2 opportunity | the water-value edges of the day's declared external curve, recomputed each block from the current SOC |
| B3 checkpoint | the trained actor at evaluation temperature |

A day on which any arm aborts is reported as aborted and left out of the paired
deltas, so a delta is always the difference of two cleared days.

Usage:
    PYTHONPATH=src python tools/eval_direct_pairs.py --checkpoint runs/<id>/best --days 18
    PYTHONPATH=src python tools/eval_direct_pairs.py --days 2   # plumbing check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import grid  # noqa: F401  ortools must load before pandas on this platform

from da_quote_map_v8 import DENSE_BOX_HIGH, LEGAL_CEILING
from local_da_benchmark_v8 import _backward, _energy_grid, _marginal
from local_da_days import DT_HOURS, STORAGE_BUSES
from local_da_days_v8 import window_day_v8
from local_da_settlement_v8 import legal_quote_order
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import EpisodeClearingError, N_BLOCKS
from rl_da_env_direct import LocalDABiddingEnvDirect
from train_local_da_v8 import block_days

TRUTHFUL = np.array([0.0, 0.4, 0.0, 0.4])
FIXED_375 = np.array([375.0, 0.4, 375.0, 0.4])
QTY = DENSE_BOX_HIGH[1]


def _constant(quote):
    return lambda env, obs, block: {nm: quote.copy() for nm in env.agent_names}


def _opportunity_policy(day):
    """Per-unit water-value tables over the declared external price curve.

    The curve is the day-ahead input the market publishes, never a realised
    price. The tables depend on the curve, not on the policy's own path, so one
    backward pass per unit per day is enough; the marginal value is read at the
    current SOC every block.
    """
    price = np.asarray(day.external_price_cny_mwh, dtype=float)
    inventory = float(price[-1])
    tables = {}
    for unit in day.storage:
        grid = _energy_grid(unit, 0.02)
        value = _backward(price, unit, dt=DT_HOURS,
                          inventory_price_cny_mwh=inventory,
                          grid=grid, levels=8)
        tables[unit.name] = (unit, grid, value)

    def policy(env, obs, block):
        t_start = block * 4
        action = {}
        for nm, (unit, grid, value) in tables.items():
            stock = float(env.prev_soc[nm]) * unit.energy_mwh
            lam = float(_marginal(value[t_start], grid, np.array([stock]))[0])
            eta = unit.eta_charge * unit.eta_discharge
            charge = max(0.0, unit.eta_charge * lam
                         - unit.degradation_cny_mwh)
            discharge = (lam / unit.eta_discharge
                         + unit.degradation_cny_mwh * (1.0 + 1.0 / eta))
            quote = np.clip(np.array([charge, QTY, discharge, QTY]),
                            0.0, LEGAL_CEILING)
            action[nm] = np.asarray(legal_quote_order(quote), dtype=float)
        return action

    return policy


def _actor_policy(trainer):
    def policy(env, obs, block):
        actions, _ = trainer._fleet_action(obs, train=False)
        return actions

    return policy


def rollout(env, pair, policy, *, blocks=N_BLOCKS):
    obs = env.reset(pair)
    total = None
    status, failure = "cleared", ""
    for block in range(blocks):
        try:
            obs, _, done, _ = env.step(policy(env, obs, block))
        except EpisodeClearingError as error:
            status, failure = "aborted", str(error)
            break
        if done:
            break
    if status == "cleared":
        ledger = env.day_settlement
        if ledger is None:
            status, failure = "aborted", "SETTLEMENT_MISSING"
        else:
            total = {nm: float(ledger["units"][nm]["economic_payoff_cny"])
                     for nm in env.agent_names}
    return {"status": status, "failure": failure, "payoff": total}


def paired_summary(deltas):
    if not deltas:
        return {"days": 0}
    values = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(0)
    draws = rng.choice(values, size=(4000, values.size), replace=True)
    means = draws.mean(axis=1)
    return {
        "days": int(values.size),
        "mean_cny": float(values.mean()),
        "median_cny": float(np.median(values)),
        "ci95_cny": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))],
        "positive_days": int(np.sum(values > 0)),
        "zero_days": int(np.sum(values == 0)),
        "worst_day_cny": float(values.min()),
        "best_day_cny": float(values.max()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None,
                        help="run directory holding best/ or final/")
    parser.add_argument("--days", type=int, default=18,
                        help="validation days, in library order")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--output", default=str(
        ROOT / "reports" / "v8" / "direct_pairs.json"))
    args = parser.parse_args(argv)

    torch_seed(args.seed)
    pairs = block_days("validation")[:args.days]
    env = LocalDABiddingEnvDirect(seconds=args.seconds)
    trainer = None
    arms = {"B0_truthful": _constant(TRUTHFUL),
            "B1_fixed375": _constant(FIXED_375)}
    trainer = DirectMATD3Trainer(env, DAV8DirectExperimentConfig())
    if args.checkpoint:
        trainer.load(Path(args.checkpoint))
    else:
        print("warning: no checkpoint; B3 is an untrained actor", file=sys.stderr)
    arms["B3_direct"] = _actor_policy(trainer)

    days = []
    for pair in pairs:
        day = window_day_v8(pair, 0, N_BLOCKS * 4,
                            soc={f"ESS{bus}": 0.5 for bus in STORAGE_BUSES},
                            quotes={f"ESS{bus}": TRUTHFUL
                                    for bus in STORAGE_BUSES})
        arms["B2_opportunity"] = _opportunity_policy(day)
        row = {"pair_id": f"{pair['load_date']}|{pair['price_date']}",
               "arms": {}}
        for name, policy in arms.items():
            row["arms"][name] = rollout(env, pair, policy)
        days.append(row)

    names = list(arms)
    deltas = {}
    for arm in names:
        if arm == "B3_direct":
            continue
        values = []
        for row in days:
            mine = row["arms"]["B3_direct"]["payoff"]
            other = row["arms"][arm]["payoff"]
            if mine is not None and other is not None:
                values.append(float(sum(mine.values()) - sum(other.values())))
        deltas[f"B3_direct - {arm}"] = paired_summary(values)

    report = {"checkpoint": args.checkpoint,
              "untrained_b3": args.checkpoint is None,
              "seconds": args.seconds,
              "seed": args.seed, "days": days, "deltas": deltas,
              "aborted_days": {
                  name: [row["pair_id"] for row in days
                         if row["arms"][name]["status"] != "cleared"]
                  for name in names}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str),
                      encoding="utf-8")
    for arm in names:
        values = [sum(row["arms"][arm]["payoff"].values()) for row in days
                  if row["arms"][arm]["payoff"]]
        mean = float(np.mean(values)) if values else float("nan")
        print(f"{arm:>16}: mean fleet day payoff {mean:9.1f} CNY "
              f"({len(values)}/{len(days)} cleared)")
    for key, summary in deltas.items():
        print(f"{key}: mean {summary.get('mean_cny', float('nan')):8.1f} "
              f"CI95 {summary.get('ci95_cny')} "
              f"positive {summary.get('positive_days')}/{summary.get('days')}")
    return 0


def torch_seed(seed):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    sys.exit(main())
