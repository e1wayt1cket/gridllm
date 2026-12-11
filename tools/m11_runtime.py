"""M11 Phase C: per-window runtime of a training day with no learning.

Each certified day runs through the direct environment and trainer with a
constant truthful quote and learning disabled, exactly as the M10 replay does.
The day is timed by phase and checked for the accounting the training loop
depends on: only cleared blocks reach the replay buffer, and the block rows of
the day settlement sum to the day ledger.

Phases are measured by wrapping the module-level functions the window calls;
`certification_s` includes the pricing re-solve and the probe certification.
`other_s` is the remainder (window construction, observations, block payoffs).

Diagnostic only. Nothing trains, selects or qualifies a policy.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import grid  # noqa: F401  ortools must load before pandas on this platform

import m10_replay
import rl_da_env_v8 as env_module
from local_da_days import load_pair
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import BLOCK_SIZE, EpisodeClearingError
from rl_da_env_direct import LocalDABiddingEnvDirect

TRUTHFUL = m10_replay.TRUTHFUL
FIELDS = ["load_date", "block", "status", "failure", "total_s", "clearing_s",
          "certification_s", "audit_s", "ac_s", "other_s", "committed_periods",
          "buffer_added", "ledger_max_error", "replay_status"]
OUT_CSV = ROOT / "reports/v8/M11_training_runtime.csv"
REPLAY_CSV = ROOT / "reports/v8/M11_replay.csv"
DEFAULT_DAYS = ["2021-06-04", "2022-06-04", "2021-12-02"]
_TIMES = {}


def _wrap(module, name, key):
    original = getattr(module, name)

    def timed(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            _TIMES[key] = _TIMES.get(key, 0.0) + time.perf_counter() - started

    setattr(module, name, timed)


def install():
    for name, key in (("clear_window", "clearing_s"),
                      ("_certify_window", "certification_s"),
                      ("physical_audit", "audit_s"),
                      ("ac_replay", "ac_s")):
        _wrap(env_module, name, key)


def replay_status():
    if not REPLAY_CSV.exists():
        return {}
    with REPLAY_CSV.open(encoding="utf-8", newline="") as handle:
        return {r["load_date"]: r["status"] for r in csv.DictReader(handle)
                if r["case"] == "day" and r["unit"] == "FLEET"}


def load_rows():
    if not OUT_CSV.exists():
        return []
    with OUT_CSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(rows):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_day(pair, seconds, recorded):
    env = LocalDABiddingEnvDirect(seconds=seconds)
    trainer = DirectMATD3Trainer(
        env, DAV8DirectExperimentConfig(start_steps=10 ** 9,
                                        batch_size=10 ** 9))
    names = list(trainer.agent_names)

    def fixed(obs, *, train):
        return ({nm: TRUTHFUL.copy() for nm in names},
                {nm: m10_replay._diag(TRUTHFUL) for nm in names})

    trainer._fleet_action = fixed
    blocks = []
    original = env.step

    def step(actions):
        block = env.block_idx
        _TIMES.clear()
        started = time.perf_counter()
        error = None
        try:
            return original(actions)
        except EpisodeClearingError as exc:
            error = str(exc)
            raise
        finally:
            total = time.perf_counter() - started
            row = {"load_date": pair["load_date"], "block": block,
                   "status": "cleared" if error is None else "aborted",
                   "failure": error or "", "total_s": round(total, 4),
                   "other_s": round(total - sum(_TIMES.values()), 4),
                   "committed_periods": min(BLOCK_SIZE,
                                            env.T - block * BLOCK_SIZE)}
            for key in ("clearing_s", "certification_s", "audit_s", "ac_s"):
                row[key] = round(_TIMES.get(key, 0.0), 4)
            blocks.append(row)

    env.step = step
    before = len(trainer.buffer)
    started = time.perf_counter()
    try:
        trainer.train_day(env, pair)
        status, failure = "cleared", ""
    except EpisodeClearingError as exc:
        status, failure = "aborted", str(exc)
    total = time.perf_counter() - started
    added = len(trainer.buffer) - before
    cleared = [b for b in blocks if b["status"] == "cleared"]
    ledger_error = ""
    if status == "cleared":
        ledger = env.day_settlement
        ledger_error = max(
            abs(sum(block[nm]["economic_payoff_cny"]
                    for block in env.block_settlement)
                - ledger["units"][nm]["economic_payoff_cny"])
            for nm in names)
    day = {"load_date": pair["load_date"], "block": "all", "status": status,
           "failure": failure, "total_s": round(total, 4),
           "clearing_s": round(sum(b["clearing_s"] for b in blocks), 4),
           "certification_s": round(sum(b["certification_s"] for b in blocks), 4),
           "audit_s": round(sum(b["audit_s"] for b in blocks), 4),
           "ac_s": round(sum(b["ac_s"] for b in blocks), 4),
           "other_s": round(sum(b["other_s"] for b in blocks), 4),
           "committed_periods": sum(b["committed_periods"] for b in cleared),
           "buffer_added": added,
           "ledger_max_error": ledger_error,
           "replay_status": recorded.get(pair["load_date"], "")}
    return [day] + blocks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--days", default=",".join(DEFAULT_DAYS))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    sample = m10_replay.sample_days()
    if args.list:
        for entry in sample:
            print(entry["load_date"], entry["price_date"])
        return 0

    install()
    recorded = replay_status()
    rows = load_rows()
    done = {r["load_date"] for r in rows if r["block"] == "all"}
    dates = [d.strip() for d in args.days.split(",") if d.strip()]
    for index, date in enumerate(dates, 1):
        if date in done:
            print(f"[{index}/{len(dates)}] {date} already recorded", flush=True)
            continue
        rows = [r for r in rows if r["load_date"] != date]
        rows.extend(run_day(load_pair(date), args.seconds, recorded))
        write(rows)
        day = next(r for r in rows if r["load_date"] == date
                   and r["block"] == "all")
        print(f"[{index}/{len(dates)}] {date} {day['status']} "
              f"{float(day['total_s']):.0f}s "
              f"buf={day['buffer_added']}", flush=True)
    print(json.dumps({"days": dates,
                      "replay_status": {d: recorded.get(d, "") for d in dates}},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
