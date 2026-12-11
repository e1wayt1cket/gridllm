"""P1 real-market regression: an unusable price must abort before payoff.

Each case records the clearing status, the price certificate, whether the
certified re-solve ran, how many blocks completed, whether a payoff and a
replay transition were produced, and the abort code and lost block steps.
Episode cases drive the trainer, so `replay_written` is the real buffer, not
an inference from the environment.

Usage:
    PYTHONPATH=src python tools/p1_real_market_regression.py
    PYTHONPATH=src python tools/p1_real_market_regression.py --seconds 300
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import grid  # noqa: F401  ortools must load before pandas on this platform
import numpy as np

from local_da_days import load_pair
from local_da_days_v8 import window_day_v8
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import (BLOCK_SIZE, GAP_TOLERANCE, N_BLOCKS, ROLL_HORIZON,
                       EpisodeClearingError)
from rl_da_env_direct import LocalDABiddingEnvDirect
from rl_da_env_v8 import clear_window_v8

DATE = "2021-12-24"
TRUTHFUL = np.array([0.0, 0.4, 0.0, 0.4])
STORAGE = (9, 14, 17, 27)
#: Recorded state of `runs/FORMAL_1e8b9f3b_seed11` episode 170 block 22.
EP170_SOC = {"ESS9": 0.10000133801334384, "ESS14": 0.12294395633432725,
             "ESS17": 0.10634637600241749, "ESS27": 0.1437499702949186}
EP170_QUOTES = {
    "ESS9": np.array([0.0006035719998180866, 1.3351440202313825e-06,
                      0.0, 0.4]),
    "ESS14": np.array([0.0, 0.4, 0.0, 0.4]),
    "ESS17": np.array([0.0, 0.4, 0.05290307477116585,
                       0.39999839663505554]),
    "ESS27": np.array([0.0, 0.4, 0.0, 0.4]),
}
COLUMNS = ["case", "date", "block", "clearing_status", "price_status",
           "price_qualification", "price_bound_cny_mwh",
           "price_max_abs_cny_mwh", "certified_resolve_ran", "gap_before_cny",
           "gap_after_cny", "blocks_completed", "payoff_computed",
           "replay_written", "episode_terminated", "abort_reason",
           "lost_block_steps", "note"]


def _truthful_soc():
    return {f"ESS{bus}": 0.5 for bus in STORAGE}


def _window(block, soc, quotes):
    pair = load_pair(DATE)
    start = block * BLOCK_SIZE
    return window_day_v8(pair, start, min(start + ROLL_HORIZON, 96),
                         soc=soc, quotes=quotes)


def _block_row(label, out, block):
    magnitude = out.get("price_magnitude") or {}
    failure = out.get("failure")
    dispatch = out.get("dispatch") or {}
    return {
        "case": label, "date": DATE, "block": block,
        "clearing_status": dispatch.get("solver_status"),
        "price_status": out.get("price_status"),
        "price_qualification": out.get("price_qualification"),
        "price_bound_cny_mwh": magnitude.get("bound_cny_mwh"),
        "price_max_abs_cny_mwh": magnitude.get("max_abs_cny_mwh"),
        "certified_resolve_ran": bool(out.get("price_retried")),
        "gap_before_cny": "",
        "gap_after_cny": "",
        "blocks_completed": int(failure is None),
        "payoff_computed": failure is None,
        "replay_written": False,
        "episode_terminated": failure is not None,
        "abort_reason": failure or "",
        "lost_block_steps": "",
        "note": "block probe; no episode or replay",
    }


def _drive(seconds, override=None):
    """One trainer-driven day with a fixed truthful policy.

    `override(env)` may replace the carried SOC and the block's actions, which
    is how the recorded episode-170 state is replayed inside a real day.
    """
    env = LocalDABiddingEnvDirect(seconds=seconds)
    trainer = DirectMATD3Trainer(
        env, DAV8DirectExperimentConfig(start_steps=10 ** 9))
    original_step = env.step
    completed = {"blocks": 0, "payoffs": 0}
    qualifications = set()

    def step(actions):
        block = env.block_idx
        fixed = {agent.name: TRUTHFUL.copy() for agent in env.rl_agents}
        if override is not None:
            replaced = override(env, block)
            if replaced is not None:
                fixed = replaced
        out = original_step(fixed)
        completed["blocks"] += 1
        completed["payoffs"] += len(out[3]["payoff"])
        qualifications.add(out[3].get("price_qualification"))
        return out

    env.step = step
    failure = None
    try:
        trainer.train_day(env, load_pair(DATE))
    except EpisodeClearingError as error:
        failure = {"code": error.failure_code, "message": str(error),
                   "block": error.block}
    last = env._last_result or {}
    return {
        "completed": completed["blocks"],
        "payoffs": completed["payoffs"],
        "buffer": len(trainer.buffer),
        "total_steps": trainer.total_steps,
        "failure": failure,
        "price_status": last.get("price_status"),
        "price_qualification": (",".join(sorted(str(q) for q in
                                                qualifications))
                                if failure is None else
                                last.get("price_qualification")),
        "price_bound_cny_mwh": (last.get("price_magnitude") or {}).get(
            "bound_cny_mwh"),
        "price_max_abs_cny_mwh": (last.get("price_magnitude") or {}).get(
            "max_abs_cny_mwh"),
        "price_retried": bool(last.get("price_retried")),
    }


def _episode_row(label, run):
    failure = run["failure"]
    return {
        "case": label, "date": DATE, "block": (failure or {}).get("block", ""),
        "clearing_status": "aborted" if failure else "cleared",
        "price_status": run["price_status"],
        "price_qualification": run["price_qualification"],
        "price_bound_cny_mwh": run["price_bound_cny_mwh"],
        "price_max_abs_cny_mwh": run["price_max_abs_cny_mwh"],
        "certified_resolve_ran": run["price_retried"],
        "gap_before_cny": "",
        "gap_after_cny": "",
        "blocks_completed": run["completed"],
        "payoff_computed": bool(run["payoffs"]),
        "replay_written": run["buffer"] > 0,
        "episode_terminated": True,
        "abort_reason": (failure or {}).get("code", ""),
        "lost_block_steps": N_BLOCKS - run["completed"],
        "note": (f"counter {run['total_steps']}, replay {run['buffer']}; "
                 "a clean day flushes all 24, a failed day nothing"
                 if failure else
                 f"counter {run['total_steps']}, replay {run['buffer']}"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--output", default=str(
        ROOT / "reports/v8/P1_regression_cases.csv"))
    parser.add_argument("--json", default=str(
        ROOT / "reports/v8/P1_regression_cases.json"))
    args = parser.parse_args(argv)
    np.random.seed(11)
    import torch
    torch.manual_seed(11)
    torch.set_num_threads(1)

    rows = []
    rows.append(_episode_row("normal_day", _drive(args.seconds)))

    def recorded(env, block):
        if block != 22:
            return None
        env.prev_soc = dict(EP170_SOC)
        return {name: EP170_QUOTES[name].copy() for name in EP170_QUOTES}

    rows.append(_episode_row("mixed_ep170_block_22",
                             _drive(args.seconds, override=recorded)))

    rows.append(_block_row(
        "ep170_block_22", clear_window_v8(
            _window(22, EP170_SOC, EP170_QUOTES),
            seconds=args.seconds, gap_tolerance=GAP_TOLERANCE), 22))

    ess14 = dict(EP170_QUOTES)
    ess14["ESS14"] = np.array([0.0, 0.4, 375.0, 0.4])
    rows.append(_block_row(
        "ep170_ess14_deviating", clear_window_v8(
            _window(22, EP170_SOC, ess14),
            seconds=args.seconds, gap_tolerance=GAP_TOLERANCE), 22))

    rows.append({
        "case": "directions_failed", "date": DATE, "block": "",
        "clearing_status": "NOT_TESTED", "price_status": "",
        "price_qualification": "", "price_bound_cny_mwh": "",
        "price_max_abs_cny_mwh": "", "certified_resolve_ran": "",
        "gap_before_cny": "", "gap_after_cny": "", "blocks_completed": "",
        "payoff_computed": "", "replay_written": "", "episode_terminated": "",
        "abort_reason": "DIRECTIONS_FAILED",
        "lost_block_steps": "",
        "note": "recorded quote/SOC state unrecoverable; retry branches are "
                "covered by tests/test_price_certification_v8.py",
    })

    pair = load_pair(DATE)
    day = window_day_v8(pair, 0, ROLL_HORIZON, soc=_truthful_soc(),
                        quotes={})
    heavy = replace(day, active_load_mw=day.active_load_mw * 10.0,
                    reactive_load_mvar=day.reactive_load_mvar * 10.0)
    rows.append(_block_row(
        "clearing_infeasible", clear_window_v8(
            heavy, seconds=args.seconds, gap_tolerance=GAP_TOLERANCE), 0))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    Path(args.json).write_text(json.dumps(rows, indent=2, default=str),
                               encoding="utf-8")
    for row in rows:
        print(json.dumps({key: row[key] for key in
                          ("case", "abort_reason", "blocks_completed",
                           "replay_written", "lost_block_steps")}))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
