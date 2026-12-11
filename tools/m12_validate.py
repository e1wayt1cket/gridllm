"""M12 Phase D: the trial checkpoint against Truthful and fixed-375.

All arms face the same validation days, the same fresh 0.5 state and the same
solver settings, and are scored by the V8 settled fleet day payoff. The
checkpoint is read from `runs/<id>/best` or any checkpoint directory; no
training runs here.

The output CSV carries one row per (day, arm). The summary JSON carries the
paired deltas on days both arms clear, the accreditation differences, and the
scarcity-day contribution. A day an arm aborts is kept in the CSV and left out
of that pair's delta.

Usage:
    PYTHONPATH=src python tools/m12_validate.py --checkpoint runs/M12_trial_seed101/best
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import grid  # noqa: F401  ortools must load before pandas on this platform

from da_quote_map_v8 import DENSE_BOX_HIGH, LEGAL_CEILING
from eval_direct_pairs import FIXED_375, torch_seed
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import E_MAX_MWH, N_BLOCKS, EpisodeClearingError
from rl_da_env_direct import LocalDABiddingEnvDirect
from train_local_da_v8 import block_days

TRUTHFUL = np.array([0.0, 0.4, 0.0, 0.4])
ARMS = ("truthful", "fixed_375", "checkpoint")
FIELDS = ["load_date", "price_date", "arm", "status", "failure",
          "fleet_settlement_cny", "ess9_cny", "ess14_cny", "ess17_cny",
          "ess27_cny", "settlement_cash_cny", "degradation_cny",
          "terminal_inventory_cny", "charge_mwh", "discharge_mwh",
          "equivalent_cycles", "raw_action_price_min", "raw_action_price_max",
          "raw_action_outside_band", "simultaneous_periods", "raw_lmp_max",
          "scarcity_day"]
OUT_CSV = ROOT / "reports/v8/M12_validation_comparison.csv"
OUT_JSON = ROOT / "reports/v8/M12_validation_summary.json"


def constant(quote):
    def policy(env, obs, block):
        return {nm: quote.copy() for nm in env.agent_names}
    return policy


def actor(trainer):
    def policy(env, obs, block):
        actions, _ = trainer._fleet_action(obs, train=False)
        return actions
    return policy


def _quote_stats(raw):
    if not raw:
        return None, None, 0
    stack = np.asarray(raw, dtype=float)
    prices = np.concatenate([stack[:, 0], stack[:, 2]])
    quantities = np.concatenate([stack[:, 1], stack[:, 3]])
    outside = int(((prices < 0.0) | (prices > LEGAL_CEILING)).sum()
                  + ((quantities < 0.0)
                     | (quantities > DENSE_BOX_HIGH[1])).sum())
    return float(prices.min()), float(prices.max()), outside


def rollout(env, pair, policy):
    obs = env.reset(pair)
    raw = []
    status, failure = "cleared", ""
    for block in range(N_BLOCKS):
        actions = policy(env, obs, block)
        raw.extend(np.asarray(actions[nm], dtype=float).copy()
                   for nm in env.agent_names)
        try:
            obs, _, done, _ = env.step(actions)
        except EpisodeClearingError as exc:
            status, failure = "aborted", str(exc)
            break
        if done:
            break
    records = env._block_records
    lmp = (np.concatenate([r["lmp"] for r in records]).max()
           if records else None)
    simultaneous = 0
    for nm in env.agent_names:
        charge = np.concatenate([r["charge"][nm] for r in records]) \
            if records else np.zeros(0)
        discharge = np.concatenate([r["discharge"][nm] for r in records]) \
            if records else np.zeros(0)
        simultaneous += int(((charge > 1e-9) & (discharge > 1e-9)).sum())
    row = {"status": status, "failure": failure, "units": {},
           "simultaneous_periods": simultaneous,
           "raw_lmp_max": None if lmp is None else float(lmp)}
    price_min, price_max, outside = _quote_stats(raw)
    row.update(raw_action_price_min=price_min, raw_action_price_max=price_max,
               raw_action_outside_band=outside)
    if status != "cleared" or env.day_settlement is None:
        return row
    ledger = env.day_settlement
    row["units"] = {nm: float(ledger["units"][nm]["economic_payoff_cny"])
                    for nm in env.agent_names}
    row.update(
        settlement_cash_cny=float(sum(ledger["units"][nm]["net_cash_cny"]
                                      for nm in env.agent_names)),
        degradation_cny=float(sum(ledger["units"][nm]["degradation_cny"]
                                  for nm in env.agent_names)),
        terminal_inventory_cny=float(sum(
            ledger["units"][nm]["inventory_value_cny"]
            for nm in env.agent_names)),
        charge_mwh=float(sum(ledger["units"][nm]["charge_mwh"]
                             for nm in env.agent_names)),
        discharge_mwh=float(sum(ledger["units"][nm]["discharge_mwh"]
                                for nm in env.agent_names)))
    row["equivalent_cycles"] = row["discharge_mwh"] / (
        len(env.agent_names) * E_MAX_MWH)
    return row


def _stats(values):
    values = [float(v) for v in values]
    if not values:
        return None
    return {"n": len(values), "mean": float(np.mean(values)),
            "median": float(np.median(values)), "min": float(np.min(values)),
            "max": float(np.max(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "positive": int(sum(1 for v in values if v > 0)),
            "positive_share": float(np.mean([v > 0 for v in values]))}


def summarize(rows, days):
    by_day = {}
    for row in rows:
        by_day.setdefault(row["load_date"], {})[row["arm"]] = row
    scarcity = {date: any(
        float(row["raw_lmp_max"]) >= 1000.0
        for row in arms.values() if row["raw_lmp_max"] not in (None, ""))
        for date, arms in by_day.items()}
    summary = {"days": days, "scarcity_days": sorted(
        [d for d, flag in scarcity.items() if flag]), "arms": {},
        "paired": {}, "accreditation_different": {}}
    for arm in ARMS:
        cleared = [by_day[d][arm] for d in days
                   if arm in by_day[d]
                   and by_day[d][arm]["status"] == "cleared"]
        summary["arms"][arm] = {
            "days_cleared": len(cleared),
            "days_aborted": len([d for d in days if arm in by_day[d]
                                 and by_day[d][arm]["status"] == "aborted"]),
            "failures": [{"load_date": d,
                          "failure": by_day[d][arm]["failure"]}
                         for d in days if arm in by_day[d]
                         and by_day[d][arm]["status"] == "aborted"],
            "fleet_settlement_cny": _stats(
                [r["fleet_settlement_cny"] for r in cleared]),
            "equivalent_cycles": _stats(
                [r["equivalent_cycles"] for r in cleared]),
        }
        for other in ARMS:
            if other == arm:
                continue
            pair = [d for d in days
                    if arm in by_day[d] and other in by_day[d]
                    and by_day[d][arm]["status"] == "cleared"
                    and by_day[d][other]["status"] == "cleared"]
            delta = {d: float(by_day[d][arm]["fleet_settlement_cny"])
                     - float(by_day[d][other]["fleet_settlement_cny"])
                     for d in pair}
            stats = _stats(delta.values())
            if stats:
                stats["worst_day"] = {"load_date": min(delta, key=delta.get),
                                      "delta_cny": delta[min(delta, key=delta.get)]}
                stats["best_day"] = {"load_date": max(delta, key=delta.get),
                                     "delta_cny": delta[max(delta, key=delta.get)]}
                stats["scarcity_sum_cny"] = float(sum(
                    v for d, v in delta.items() if scarcity.get(d)))
                stats["non_scarcity_sum_cny"] = float(sum(
                    v for d, v in delta.items() if not scarcity.get(d)))
            summary["paired"][f"{arm}_minus_{other}"] = stats
            summary["accreditation_different"][f"{arm}_vs_{other}"] = [
                {"load_date": d, "arm_status": by_day[d][arm]["status"],
                 "other_status": by_day[d][other]["status"]}
                for d in days if arm in by_day[d] and other in by_day[d]
                and by_day[d][arm]["status"] != by_day[d][other]["status"]]
    return summary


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--days", type=int, default=18)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    torch_seed(args.seed)
    pairs = block_days("validation")[:args.days]
    if args.list:
        for pair in pairs:
            print(pair["load_date"], pair["price_date"])
        return 0

    env = LocalDABiddingEnvDirect(seconds=args.seconds)
    trainer = DirectMATD3Trainer(env, DAV8DirectExperimentConfig())
    trainer.load(Path(args.checkpoint))
    policies = {"truthful": constant(TRUTHFUL),
                "fixed_375": constant(FIXED_375),
                "checkpoint": actor(trainer)}

    rows = load_rows()
    done = {date for date in {r["load_date"] for r in rows}
            if {r["arm"] for r in rows if r["load_date"] == date} >= set(ARMS)}
    dates = [pair["load_date"] for pair in pairs]
    for index, pair in enumerate(pairs, 1):
        date = pair["load_date"]
        if date in done:
            print(f"[{index}/{len(pairs)}] {date} already recorded", flush=True)
            continue
        rows = [r for r in rows if r["load_date"] != date]
        for arm in ARMS:
            out = rollout(env, pair, policies[arm])
            row = {field: "" for field in FIELDS}
            row.update(load_date=date, price_date=pair["price_date"], arm=arm,
                       status=out["status"], failure=out["failure"],
                       simultaneous_periods=out["simultaneous_periods"],
                       raw_lmp_max="" if out["raw_lmp_max"] is None
                       else out["raw_lmp_max"],
                       raw_action_price_min="" if out["raw_action_price_min"]
                       is None else out["raw_action_price_min"],
                       raw_action_price_max="" if out["raw_action_price_max"]
                       is None else out["raw_action_price_max"],
                       raw_action_outside_band=out["raw_action_outside_band"])
            if out["units"]:
                row["fleet_settlement_cny"] = float(sum(out["units"].values()))
                row["ess9_cny"] = out["units"].get("ESS9")
                row["ess14_cny"] = out["units"].get("ESS14")
                row["ess17_cny"] = out["units"].get("ESS17")
                row["ess27_cny"] = out["units"].get("ESS27")
                for key in ("settlement_cash_cny", "degradation_cny",
                            "terminal_inventory_cny", "charge_mwh",
                            "discharge_mwh", "equivalent_cycles"):
                    row[key] = out[key]
            rows.append(row)
        write(rows)
        print(f"[{index}/{len(pairs)}] {date} "
              + " ".join(f"{arm}={next(r['status'] for r in rows if r['load_date'] == date and r['arm'] == arm)}"
                         for arm in ARMS), flush=True)

    summary = summarize(rows, dates)
    for date in dates:
        for row in [r for r in rows if r["load_date"] == date]:
            row["scarcity_day"] = date in summary["scarcity_days"]
    write(rows)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["paired"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
