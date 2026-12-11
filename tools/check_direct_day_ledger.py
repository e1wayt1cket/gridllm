"""Reconcile one real day's training reward against the v8 settlement ledger.

The direct trainer's per-block reward is the settled payoff, so one episode has
to satisfy

    100 * sum_t r_{i,t} = sum_blocks cash_i(block) + inventory_i(day)

with the terminal stock in exactly one block, 24 blocks in order, and `done`
only on the last. This tool spends one cleared training day on the real market
and rebuilds each block's cash from the settlement's own `nodal_post`, the
dispatch arrays the environment kept, and `local_da_accounting.unit_cash`. It
then compares that rebuild with the environment's block ledger, the day ledger
and the replay buffer. The raw-LMP payoff is reported beside it as the
counterfactual it now is, not as the reward.

Usage:
    PYTHONPATH=src python tools/check_direct_day_ledger.py
    PYTHONPATH=src python tools/check_direct_day_ledger.py --seconds 300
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

from local_da_accounting import unit_cash
from local_da_days_v8 import window_day_v8
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import SOC0, N_BLOCKS, EpisodeClearingError
from rl_da_env_direct import LocalDABiddingEnvDirect
from rl_spec_v8 import REWARD_REFERENCE_QUOTE
from train_local_da_v8 import train_days

TOL = 1e-6
REWARD_TOL = 1e-3


def _joined(records, key, name):
    return np.concatenate([record[key][name] for record in records])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="per-window solver limit")
    parser.add_argument("--max-days", type=int, default=6)
    parser.add_argument("--output", default=str(
        ROOT / "reports" / "v8" / "direct_day_ledger.json"))
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    env = LocalDABiddingEnvDirect(seconds=args.seconds)
    trainer = DirectMATD3Trainer(
        env, DAV8DirectExperimentConfig(start_steps=10 ** 9))

    used, out, aborted = None, None, []
    for pair in train_days()[:args.max_days]:
        try:
            out = trainer.train_day(env, pair)
        except EpisodeClearingError as error:
            aborted.append({"day": pair["load_date"], "error": str(error)})
            continue
        used = out["pair_id"]
        break
    if used is None:
        print(json.dumps({"status": "aborted", "aborted_days": aborted},
                         indent=2))
        return 2

    names = trainer.agent_names
    records = env._block_records
    blocks = [len(record["lmp"]) for record in records]
    starts = np.cumsum([0] + blocks).astype(int)
    nodal = np.asarray(env.day_settlement["prices"]["nodal_post"], dtype=float)
    full = window_day_v8(
        env.pair, 0, env.T, soc={nm: SOC0 for nm in names},
        quotes={nm: np.array(REWARD_REFERENCE_QUOTE, dtype=float)
                for nm in names})
    charge = {nm: _joined(records, "charge", nm) for nm in names}
    discharge = {nm: _joined(records, "discharge", nm) for nm in names}

    rebuilt = []
    for block, count in enumerate(blocks):
        start, stop = int(starts[block]), int(starts[block] + count)
        rows = {}
        for unit in full.storage:
            rows[unit.name] = unit_cash(
                full, unit,
                charge=charge[unit.name][start:stop],
                discharge=discharge[unit.name][start:stop],
                price=nodal[start:stop, unit.bus])
        rebuilt.append(rows)
    for unit in full.storage:
        rebuilt[-1][unit.name]["economic_payoff_cny"] += float(
            env.day_settlement["units"][unit.name]["inventory_value_cny"])

    buffer_rows = list(trainer.buffer.buffer)
    day_units = env.day_settlement["units"]
    checks = {
        "blocks_in_order": blocks == [4] * N_BLOCKS,
        "twenty_four_blocks": len(records) == N_BLOCKS,
        "buffer_len_24": len(buffer_rows) == N_BLOCKS,
        "done_last_only": (
            all(float(row[4]) == 0.0 for row in buffer_rows[:-1])
            and float(buffer_rows[-1][4]) == 1.0),
    }

    block_error = max(
        abs(float(env.block_settlement[block][nm]["economic_payoff_cny"])
            - rebuilt[block][nm]["economic_payoff_cny"])
        for block in range(N_BLOCKS) for nm in names)
    day_error = max(
        abs(sum(env.block_settlement[block][nm]["economic_payoff_cny"]
                for block in range(N_BLOCKS))
            - float(day_units[nm]["economic_payoff_cny"]))
        for nm in names)
    reward_error = max(
        abs(float(np.asarray(buffer_rows[block][2])[j])
            * trainer.experiment.fixed_scale
            - float(env.block_settlement[block][nm]["economic_payoff_cny"]))
        for block in range(N_BLOCKS) for j, nm in enumerate(names))
    inventory_blocks = {
        nm: [block for block in range(N_BLOCKS)
             if abs(float(env.block_settlement[block][nm]
                          ["inventory_value_cny"])) > TOL]
        for nm in names}
    checks["block_ledger_equals_rebuild"] = block_error <= TOL
    checks["day_ledger_equals_block_sum"] = day_error <= TOL
    checks["buffer_equals_block_ledger"] = reward_error <= REWARD_TOL
    checks["inventory_once_at_last_block"] = all(
        values == [N_BLOCKS - 1] for values in inventory_blocks.values())

    per_unit = {
        nm: {
            "settlement_cash_profit_cny":
                float(day_units[nm]["net_cash_cny"]),
            "degradation_cny": float(day_units[nm]["degradation_cny"]),
            "terminal_inventory_cny":
                float(day_units[nm]["inventory_value_cny"]),
            "settlement_payoff_cny":
                float(day_units[nm]["economic_payoff_cny"]),
            "raw_lmp_counterfactual_cny":
                float(out["raw_lmp_counterfactual_profit"][nm]),
        }
        for nm in names}
    for j, nm in enumerate(names):
        per_unit[nm]["training_return_cny"] = float(sum(
            float(np.asarray(row[2])[j]) * trainer.experiment.fixed_scale
            for row in buffer_rows))

    report = {
        "day": used,
        "seconds": args.seconds,
        "seed": args.seed,
        "aborted_days": aborted,
        "blocks": N_BLOCKS,
        "reward_version": "settlement_v1",
        "per_unit": per_unit,
        "max_errors": {
            "block_ledger_cny": block_error,
            "day_ledger_cny": day_error,
            "reward_cny": reward_error,
        },
        "inventory_blocks": inventory_blocks,
        "checks": checks,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str),
                      encoding="utf-8")
    print(json.dumps({"day": used, "checks": checks,
                      "max_errors": report["max_errors"],
                      "per_unit": per_unit,
                      "aborted_days": aborted}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
