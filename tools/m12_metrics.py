"""M12: assemble the trial's per-episode and per-round metrics.

Reads only a finished or paused run directory: `run_manifest.json`,
`episodes.csv`, `eval_history.json`, `train.log` timestamps and the
TensorBoard scalar `train/run/clearing_seconds`. No training happens here.

Per-episode wall time is the gap to the previous log line, so a validation
block is not charged to the next episode. `update_estimate_seconds` is that
wall time minus the recorded clearing time; it is a derived figure, not a
measured update duration.

Usage:
    PYTHONPATH=src python tools/m12_metrics.py --run runs/M12_trial_seed101
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import grid  # noqa: F401  ortools must load before pandas on this platform

from rl_da_env import N_BLOCKS

STAGES = (("CLEAR_INFEASIBLE", "clearing"),
          ("CLEAR_UNPROVEN", "clearing"),
          ("DIRECTIONS_FAILED", "clearing"),
          ("REFERENCE_INFEASIBLE", "clearing"),
          ("PRICE_UNQUALIFIED_STABILITY", "price_certification"),
          ("PRICE_UNQUALIFIED_MAGNITUDE", "price_certification"),
          ("PRICE_SOLVE_FAILED", "price_certification"),
          ("PHYSICAL_AUDIT_FAILED", "physical_audit"),
          ("AC_REPLAY_FAILED", "ac_replay"))
FIELDS = ["row_type", "round", "episode", "status", "failure", "stage",
          "pair_id", "reward_fleet_cny", "settlement_cash_fleet_cny",
          "degradation_fleet_cny", "terminal_inventory_fleet_cny",
          "identity_error_cny", "nominal_windows", "effective_windows",
          "effective_periods", "buffer_writes", "gradient_updates",
          "episode_seconds", "clearing_seconds",
          "update_estimate_seconds", "mean_fleet_settlement_cny",
          "worst_case_mean_fleet_payoff", "median_fleet_payoff",
          "aborted_days", "positive_days"]
LOG_LINE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) (start|ep|val|new best|stop)\b")


def stage(failure):
    for prefix, name in STAGES:
        if failure.startswith(prefix):
            return name
    return "unknown"


def episode_times(path):
    events = []
    if not path.exists():
        return events
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LOG_LINE.match(line)
        if not match:
            continue
        stamp, kind = match.groups()
        events.append((dt.datetime.fromisoformat(stamp), kind, line))
    times = {}
    previous = None
    for stamp, kind, line in events:
        if kind in ("start", "ep") and previous is not None:
            episode = re.search(r"ep (\d+)/", line)
            if episode:
                times[int(episode.group(1))] = (
                    stamp - previous).total_seconds()
        previous = stamp
    return times


def clearing_seconds(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator)
    directory = run_dir / "tensorboard"
    if not directory.is_dir():
        return {}
    accumulator = EventAccumulator(str(directory))
    accumulator.Reload()
    if "train/run/clearing_seconds" not in accumulator.Tags()["scalars"]:
        return {}
    return {int(event.step): float(event.value)
            for event in accumulator.Scalars("train/run/clearing_seconds")}


def build(run_dir):
    manifest = json.loads((run_dir / "run_manifest.json").read_text(
        encoding="utf-8"))
    with (run_dir / "episodes.csv").open(encoding="utf-8", newline="") as f:
        episodes = list(csv.DictReader(f))
    evaluations = (json.loads((run_dir / "eval_history.json").read_text(
        encoding="utf-8"))
        if (run_dir / "eval_history.json").exists() else [])
    wall = episode_times(run_dir / "train.log")
    clearing = clearing_seconds(run_dir)

    rows = []
    previous_updates = 0
    for record in episodes:
        episode = int(record["episode"])
        status = record["status"]
        failure = record.get("failure") or ""
        windows = N_BLOCKS
        if status == "aborted":
            match = re.search(r"block (\d+)", failure)
            windows = int(match.group(1)) if match else 0
        updates = int(float(record.get("updates") or 0))
        reward = record.get("payoff_fleet_cny") or ""
        cash = record.get("settlement_cash_profit_fleet_cny") or ""
        degradation = record.get("degradation_fleet_cny") or ""
        inventory = record.get("terminal_inventory_fleet_cny") or ""
        identity = ""
        if status == "cleared":
            identity = abs(float(cash) - float(degradation)
                           + float(inventory) - float(reward))
        seconds = wall.get(episode)
        clear_s = clearing.get(int(float(record.get("total_steps") or 0)))
        row = {
            "row_type": "episode", "round": record["round"],
            "episode": episode, "status": status, "failure": failure,
            "stage": "" if status == "cleared" else stage(failure),
            "pair_id": record["pair_id"], "reward_fleet_cny": reward,
            "settlement_cash_fleet_cny": cash,
            "degradation_fleet_cny": degradation,
            "terminal_inventory_fleet_cny": inventory,
            "identity_error_cny": identity,
            "nominal_windows": windows, "effective_windows": windows,
            "effective_periods": windows * 4,
            "buffer_writes": N_BLOCKS if status == "cleared" else 0,
            "gradient_updates": updates - previous_updates,
            "episode_seconds": "" if seconds is None else round(seconds, 2),
            "clearing_seconds": "" if clear_s is None else round(clear_s, 2),
            "update_estimate_seconds": ("" if seconds is None
                                        or clear_s is None
                                        else round(seconds - clear_s, 2)),
            "mean_fleet_settlement_cny": "", "worst_case_mean_fleet_payoff": "",
            "median_fleet_payoff": "", "aborted_days": "",
            "positive_days": ""}
        rows.append(row)
        previous_updates = updates

    for evaluation in evaluations:
        rows.append({
            "row_type": "validation", "round": evaluation.get("round"),
            "episode": evaluation.get("episode"), "status": "validation",
            "failure": "", "stage": "", "pair_id": "",
            "reward_fleet_cny": "", "settlement_cash_fleet_cny": "",
            "degradation_fleet_cny": "", "terminal_inventory_fleet_cny": "",
            "identity_error_cny": "", "nominal_windows": "",
            "effective_windows": "", "effective_periods": "",
            "buffer_writes": "", "gradient_updates": "",
            "episode_seconds": "", "clearing_seconds": "",
            "update_estimate_seconds": "",
            "mean_fleet_settlement_cny":
                evaluation.get("mean_fleet_payoff"),
            "worst_case_mean_fleet_payoff":
                evaluation.get("worst_case_mean_fleet_payoff"),
            "median_fleet_payoff": evaluation.get("median_fleet_payoff"),
            "aborted_days": evaluation.get("aborted_days"),
            "positive_days": evaluation.get("positive_days")})
    return manifest, rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", default=str(
        ROOT / "reports/v8/M12_training_metrics.csv"))
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    manifest, rows = build(run_dir)
    output = Path(args.output)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    episodes = [r for r in rows if r["row_type"] == "episode"]
    aborts = [r for r in episodes if r["status"] == "aborted"]
    print(json.dumps({
        "run_dir": str(run_dir),
        "episodes": len(episodes),
        "aborted": len(aborts),
        "abort_stages": {name: sum(1 for r in aborts if r["stage"] == name)
                         for name in ("clearing", "price_certification",
                                      "physical_audit", "ac_replay")},
        "effective_windows": int(sum(int(r["effective_windows"])
                                     for r in episodes)),
        "buffer_writes": int(sum(int(r["buffer_writes"]) for r in episodes)),
        "ledger_identity_max": (max([float(r["identity_error_cny"])
                                     for r in episodes
                                     if r["identity_error_cny"] != ""] or [0])),
        "validation": [{key: row[key] for key in
                        ("round", "mean_fleet_settlement_cny",
                         "worst_case_mean_fleet_payoff", "aborted_days")}
                       for row in rows if row["row_type"] == "validation"],
        "stop_reason": manifest.get("stop_reason"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
