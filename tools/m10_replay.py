"""Fixed-input replay: old raw-LMP reward against the v8 settlement reward.

The fourteen days are the certified one-per-month sample already used by the
full-information probe. Each day is replayed with a constant truthful quote
through the real rolling-window environment and the direct trainer, with
learning disabled, so the only thing that differs from a training day is that
the quote does not move. The trainer's write path is exercised unchanged, so
`replay_written` is what the buffer actually received.

Two states are added beside the fourteen days:

* `fleet_absent` clears 2021-09-02 with zero quantities on the whole day. The
  window is infeasible, which is not an ordinary feasible no-storage day.
* `price_cert_failure` replays the recorded episode-170 block 22, whose pricing
  solve fails magnitude certification.

Diagnostic only. Nothing here trains, selects or qualifies a policy.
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

import grid  # noqa: F401  ortools must load before pandas on this platform

from local_da_days import load_pair
from local_da_days_v8 import window_day_v8
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import (BLOCK_SIZE, E_MAX_MWH, GAP_TOLERANCE, N_BLOCKS,
                       ROLL_HORIZON, SOC0, EpisodeClearingError,
                       storage_agents)
from rl_da_env_direct import LocalDABiddingEnvDirect
from rl_da_env_v8 import clear_window_v8

TRUTHFUL = np.array([0.0, 0.4, 0.0, 0.4])
ZERO = np.array([0.0, 0.0, 0.0, 0.0])
V3 = ROOT / "reports/candidate_days_v3_2026-11-17/evidence"
QUALIFICATION = ROOT / "reports/v8/qualification_summary.json"
OUT_CSV = ROOT / "reports/v8/M10_14day_replay.csv"
OUT_JSON = ROOT / "reports/v8/M10_14day_replay_summary.json"

FIELDS = [
    "case", "load_date", "price_date", "unit", "status", "failure",
    "price_status", "price_qualification", "physical_audit", "ac_replay",
    "raw_lmp_min", "raw_lmp_max", "nodal_post_min", "nodal_post_max",
    "raw_lmp_payoff_cny", "settlement_cash_cny", "degradation_cny",
    "terminal_inventory_cny", "new_reward_cny", "terminal_soc",
    "trading_periods", "charge_mwh", "discharge_mwh", "replay_written",
    "raw_lmp_at_charge", "nodal_post_at_charge", "note",
]


def sample_days():
    """One certified day per month in split order, as the prior probe used."""
    split = json.loads((V3 / "split.json").read_text(encoding="utf-8"))
    rejected = set(json.loads(
        QUALIFICATION.read_text(encoding="utf-8"))["unqualified_days"])
    seen, picked = set(), []
    for block in ("train", "validation", "test", "holiday"):
        for entry in split["pairs"][block]:
            date, price_date = entry.split("|")
            month = date[:7]
            if date in rejected or month in seen:
                continue
            seen.add(month)
            picked.append({"load_date": date, "price_date": price_date})
    picked.sort(key=lambda row: row["load_date"])
    return picked


def _diag(quote):
    return {"gates": np.zeros(2), "probs": np.zeros(2),
            "gate_logits": np.zeros(2), "price_logits": np.zeros(4),
            "raw_gate_logits": np.zeros(2), "raw_price_logits": np.zeros(4),
            "quotes": np.array(quote, dtype=float),
            "price_quotes": np.array(quote, dtype=float), "sampled": np.zeros(2),
            "explored": np.zeros(2), "exploration_source": np.zeros(2),
            "mode": 0}


def _empty(day, case):
    row = {field: None for field in FIELDS}
    row.update(case=case, load_date=day, price_date="", unit="FLEET",
               replay_written=False)
    return row


def _unit_row(case, pair, unit, infos, audits, env, out, written):
    ledger = env.day_settlement
    raw = np.concatenate([record["lmp"][:, unit.bus]
                          for record in env._block_records])
    nodal = np.asarray(ledger["prices"]["nodal_post"], dtype=float)
    charge = np.concatenate([record["charge"][unit.name]
                             for record in env._block_records])
    active = charge > 1e-9
    raw_at = float(raw[active].min()) if active.any() else None
    nodal_at = None
    if active.any():
        index = int(np.where(active)[0][np.argmin(raw[active])])
        nodal_at = float(nodal[index, unit.bus])
    row = _empty(pair["load_date"], case)
    row.update(
        price_date=pair["price_date"], unit=unit.name, status="cleared",
        failure="",
        price_status="|".join(sorted({str(i.get("price_status"))
                                      for i in infos})),
        price_qualification="|".join(sorted({str(i.get("price_qualification"))
                                             for i in infos})),
        physical_audit=bool(all(
            (a.get("physical_audit") or {}).get("passed") for a in audits)),
        ac_replay=bool(all((a.get("ac_replay") or {}).get("passed")
                           for a in audits)),
        raw_lmp_min=float(raw.min()), raw_lmp_max=float(raw.max()),
        nodal_post_min=float(nodal[:, unit.bus].min()),
        nodal_post_max=float(nodal[:, unit.bus].max()),
        raw_lmp_payoff_cny=float(
            out["raw_lmp_counterfactual_profit"][unit.name]),
        settlement_cash_cny=float(
            ledger["units"][unit.name]["net_cash_cny"]),
        degradation_cny=float(ledger["units"][unit.name]["degradation_cny"]),
        terminal_inventory_cny=float(
            ledger["units"][unit.name]["inventory_value_cny"]),
        new_reward_cny=float(
            ledger["units"][unit.name]["economic_payoff_cny"]),
        terminal_soc=float(out["soc_end"][unit.name]),
        trading_periods=int(out["trading_periods"][unit.name]),
        charge_mwh=float(out["charge_mwh"][unit.name]),
        discharge_mwh=float(out["discharge_mwh"][unit.name]),
        raw_lmp_at_charge=raw_at, nodal_post_at_charge=nodal_at,
        replay_written=written)
    return row


def _fleet_row(case, pair, infos, audits, env, out, written):
    ledger = env.day_settlement
    units = list(ledger["units"])
    nodal = np.asarray(ledger["prices"]["nodal_post"], dtype=float)
    raw = np.concatenate([record["lmp"] for record in env._block_records],
                         axis=0)
    row = _empty(pair["load_date"], case)
    row.update(
        price_date=pair["price_date"], status="cleared", failure="",
        price_status="|".join(sorted({str(i.get("price_status"))
                                      for i in infos})),
        price_qualification="|".join(sorted({str(i.get("price_qualification"))
                                             for i in infos})),
        physical_audit=bool(all(
            (a.get("physical_audit") or {}).get("passed") for a in audits)),
        ac_replay=bool(all((a.get("ac_replay") or {}).get("passed")
                           for a in audits)),
        raw_lmp_min=float(raw.min()), raw_lmp_max=float(raw.max()),
        nodal_post_min=float(nodal.min()), nodal_post_max=float(nodal.max()),
        raw_lmp_payoff_cny=float(sum(
            out["raw_lmp_counterfactual_profit"][nm] for nm in units)),
        terminal_soc=None, replay_written=written)
    for field, key in (("settlement_cash_cny", "net_cash_cny"),
                       ("degradation_cny", "degradation_cny"),
                       ("terminal_inventory_cny", "inventory_value_cny"),
                       ("new_reward_cny", "economic_payoff_cny")):
        row[field] = float(sum(ledger["units"][nm][key] for nm in units))
    row["trading_periods"] = int(sum(out["trading_periods"].values()))
    row["charge_mwh"] = float(sum(out["charge_mwh"].values()))
    row["discharge_mwh"] = float(sum(out["discharge_mwh"].values()))
    return row


def run_day(pair, seconds, quote=TRUTHFUL):
    env = LocalDABiddingEnvDirect(seconds=seconds)
    trainer = DirectMATD3Trainer(
        env, DAV8DirectExperimentConfig(start_steps=10 ** 9,
                                        batch_size=10 ** 9))
    names = list(trainer.agent_names)
    quote = np.array(quote, dtype=float)

    def fixed(obs, *, train):
        return ({nm: quote.copy() for nm in names},
                {nm: _diag(quote) for nm in names})

    trainer._fleet_action = fixed
    infos, audits = [], []
    original = env.step

    def step(actions):
        out = original(actions)
        infos.append(out[3])
        audits.append(env._last_result)
        return out

    env.step = step
    before = len(trainer.buffer)
    try:
        out = trainer.train_day(env, pair)
    except EpisodeClearingError as error:
        after = len(trainer.buffer)
        result = env._last_result or {}
        row = _empty(pair["load_date"], "day")
        row.update(
            price_date=pair["price_date"], status="aborted", failure=str(error),
            price_status=result.get("price_status"),
            price_qualification=result.get("price_qualification"),
            physical_audit=(result.get("physical_audit") or {}).get("passed"),
            ac_replay=(result.get("ac_replay") or {}).get("passed"),
            replay_written=bool(after - before))
        return [row]
    after = len(trainer.buffer)
    written = bool(after - before)
    units = storage_agents()
    rows = [_unit_row("day", pair, unit, infos, audits, env, out, written)
            for unit in units]
    rows.append(_fleet_row("day", pair, infos, audits, env, out, written))
    return rows


def run_window_case(case, load_date, quotes, seconds, note):
    pair = load_pair(load_date)
    names = sorted(quotes)
    day = window_day_v8(pair, 0, 96, soc={nm: SOC0 for nm in names},
                        quotes=quotes)
    out = clear_window_v8(day, seconds=seconds, gap_tolerance=GAP_TOLERANCE)
    row = _empty(load_date, case)
    row.update(
        price_date=pair.get("price_date", ""), status=(
            "cleared" if out["failure"] is None else "aborted"),
        failure=out["failure"] or "",
        price_status=out.get("price_status"),
        price_qualification=out.get("price_qualification"),
        physical_audit=(out.get("physical_audit") or {}).get("passed"),
        ac_replay=(out.get("ac_replay") or {}).get("passed"),
        replay_written=False, note=note)
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30.0,
                        help="per-window solver limit")
    parser.add_argument("--limit", type=int, default=None,
                        help="first N days only, for a plumbing check")
    args = parser.parse_args(argv)

    days = sample_days()
    if args.limit:
        days = days[:args.limit]
    print(f"{len(days)} days", flush=True)

    rows = []
    for index, entry in enumerate(days, 1):
        pair = load_pair(entry["load_date"])
        rows.extend(run_day(pair, args.seconds))
        print(f"[{index}/{len(days)}] {pair['load_date']} done", flush=True)

    if args.limit is None:
        rows.append(run_window_case(
            "fleet_absent", "2021-09-02",
            {nm: ZERO.copy() for nm in
             ("ESS9", "ESS14", "ESS17", "ESS27")},
            max(args.seconds, 60.0),
            "zero quantities on the whole day; not an ordinary feasible "
            "no-storage day"))
        rows.append(run_window_case(
            "price_cert_failure", "2021-12-24",
            {"ESS9": np.array([0.0006035719998180866, 1.3351440202313825e-06,
                               0.0, 0.4]),
             "ESS14": np.array([0.0, 0.4, 0.0, 0.4]),
             "ESS17": np.array([0.0, 0.4, 0.05290307477116585,
                                0.39999839663505554]),
             "ESS27": np.array([0.0, 0.4, 0.0, 0.4])},
            max(args.seconds, 60.0),
            "episode-170 block 22 with its recorded SOC; whole-day shape "
            "for the price certificate only"))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    cleared = [row for row in rows if row["status"] == "cleared"
               and row["unit"] == "FLEET"]
    summary = {
        "days": len(days),
        "rows": len(rows),
        "cleared_days": len(cleared),
        "aborted_days": len([row for row in rows if row["status"] != "cleared"
                             and row["unit"] == "FLEET"]),
        "fleet": {
            "raw_lmp_payoff_cny": [float(row["raw_lmp_payoff_cny"])
                                   for row in cleared],
            "settlement_cash_cny": [float(row["settlement_cash_cny"])
                                    for row in cleared],
            "degradation_cny": [float(row["degradation_cny"])
                                for row in cleared],
            "terminal_inventory_cny": [float(row["terminal_inventory_cny"])
                                       for row in cleared],
            "new_reward_cny": [float(row["new_reward_cny"])
                               for row in cleared],
        },
        "replay_written_days": [row["load_date"] for row in cleared
                                if row["replay_written"]],
    }
    for name, values in summary["fleet"].items():
        summary["fleet"][name] = {
            "mean": float(np.mean(values)), "median": float(np.median(values)),
            "min": float(np.min(values)), "max": float(np.max(values))}
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["fleet"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
