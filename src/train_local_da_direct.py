"""Formal direct-MATD3 entry: one seed, scored on each validation day's payoff.

The scheduling, stop rule, resume checks and manifest shape are the v8
launcher's; this module reuses its helpers rather than restating them. Two
things differ, and they are the point of the direct design. A validation round
is ranked by the **absolute fleet day payoff** the policy earns from a fresh
0.5 state, not by a delta against a reference arm that inherits the policy's
own SOC path. And there is no reference arm to compare against: the direct
environment does not clear one, so the day evaluator here reads only the
settled payoff.

Test and holiday blocks are recorded but never cleared. Every bound is passed
by the caller from the frozen config; a resume refuses a directory whose stop
rule differs. A populated run directory is a refusal.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch

import grid  # noqa: F401  ortools must load before pandas on this platform
from direct_tensorboard import DirectTensorBoard
from local_da_days import LIBRARY
from rl_da_env import N_BLOCKS, EpisodeClearingError
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env_direct import LocalDABiddingEnvDirect
from rl_spec_direct import ACTION_STORAGE_QUOTE_DIRECT
from train_local_da_v8 import (block_days, budget_problems, bundle_data,
                               code_revision, completed_rounds,
                               episode_budget, library_blocks, now,
                               resume_position, resume_rule_checks,
                               round_cap_reached, train_days, write_json)

ROOT = Path.cwd()
RUNS = ROOT / "runs"
SNAPSHOTS = ROOT / "snapshots"
ENV_NAME = "local_da_direct_v8"
METRIC = "fleet_day_settlement_cny"
PAYOFF_BASIS = "settlement_v1"

try:
    import psutil

    _PROCESS = psutil.Process()
except ImportError:  # resident memory is a dashboard cue, not a run record
    _PROCESS = None


def resident_mb():
    if _PROCESS is None:
        return None
    return _PROCESS.memory_info().rss / (1024.0 * 1024.0)


def fleet_payoff(day: dict) -> float:
    """The fleet's settled day payoff; `G_policy` is on the V8 ledger."""
    return float(sum(day["G_policy"].values()))


def selection_key(row: dict) -> tuple:
    """Rank a round by its worst-case fleet day payoff.

    An aborted day is charged at the round's own worst cleared payoff over the
    full day count, exactly as the v8 key charges it, so two rounds with
    different abort counts are comparable. The abort count is a tie-break.
    """
    score = row.get("worst_case_mean_fleet_payoff")
    if score is None:
        score = row.get("mean_fleet_payoff", row.get("value"))
    score = -math.inf if score is None else float(score)
    aborted = row.get("aborted_days")
    aborted = math.inf if aborted is None else float(aborted)
    return (-score, aborted)


def no_improvement_streak(evaluations: Sequence[dict]) -> int:
    if not evaluations:
        return 0
    best_idx = min(range(len(evaluations)),
                   key=lambda i: selection_key(evaluations[i]))
    return len(evaluations) - 1 - best_idx


def should_early_stop(round_idx: int, evaluations: Sequence[dict],
                      patience: int, min_rounds: int) -> bool:
    if patience <= 0 or round_idx < max(int(min_rounds), 0):
        return False
    return no_improvement_streak(evaluations) >= patience


def worst_case_mean(fleet: Sequence[float], aborted: int,
                    n_days: int) -> float:
    if not fleet:
        return -math.inf
    return float((sum(fleet) + float(np.min(fleet)) * aborted) / n_days)


def eval_day(trainer, env, pair) -> dict:
    """One day cleared with the policy at evaluation temperature.

    A window the market cannot clear ends the day without a value; the day is
    recorded as aborted rather than scored. The direct environment has no
    reference arm, so the day carries the settled payoff and nothing else.
    """
    obs = env.reset(pair)
    soc_min = {nm: float("inf") for nm in trainer.agent_names}
    soc_max = {nm: -float("inf") for nm in trainer.agent_names}
    failure = None
    for _ in range(N_BLOCKS):
        actions, _ = trainer._fleet_action(obs, train=False)
        try:
            obs, _, done, info = env.step(actions)
        except EpisodeClearingError as error:
            failure = str(error)
            break
        for nm in trainer.agent_names:
            soc_min[nm] = min(soc_min[nm], float(env.prev_soc[nm]))
            soc_max[nm] = max(soc_max[nm], float(env.prev_soc[nm]))
        if done:
            break
    pair_id = f"{pair['load_date']}|{pair['price_date']}"
    if failure is not None:
        return {"pair_id": pair_id, "status": "aborted", "failure": failure,
                "G_policy": None, "soc_min": None, "soc_max": None,
                "gap_solved_blocks": env.gap_solved_blocks,
                "price_retried_blocks": env.price_retried_blocks}
    ledger = env.day_settlement
    if ledger is None:
        return {"pair_id": pair_id, "status": "aborted",
                "failure": "SETTLEMENT_MISSING", "G_policy": None,
                "soc_min": None, "soc_max": None,
                "gap_solved_blocks": env.gap_solved_blocks,
                "price_retried_blocks": env.price_retried_blocks}
    units = trainer.agent_names
    return {
        "pair_id": pair_id, "status": "cleared", "failure": "",
        "payoff_basis": PAYOFF_BASIS,
        "G_policy": {nm: float(ledger["units"][nm]["economic_payoff_cny"])
                     for nm in units},
        "settlement_cash_profit": {
            nm: float(ledger["units"][nm]["net_cash_cny"]) for nm in units},
        "terminal_inventory_value": {
            nm: float(ledger["units"][nm]["inventory_value_cny"])
            for nm in units},
        "degradation_cost": {
            nm: float(ledger["units"][nm]["degradation_cny"]) for nm in units},
        "trading_periods": {nm: int(env.day_activity[nm]["trading_periods"])
                            for nm in units},
        "charge_periods": {nm: int(env.day_activity[nm]["charge_periods"])
                           for nm in units},
        "discharge_periods": {nm: int(env.day_activity[nm]["discharge_periods"])
                              for nm in units},
        "charge_mwh": {nm: float(ledger["units"][nm]["charge_mwh"])
                       for nm in units},
        "discharge_mwh": {nm: float(ledger["units"][nm]["discharge_mwh"])
                          for nm in units},
        "soc_min": soc_min, "soc_max": soc_max,
        "gap_solved_blocks": env.gap_solved_blocks,
        "price_retried_blocks": env.price_retried_blocks}


def evaluate(trainer, env, pairs: Sequence[dict]) -> dict:
    """The day's own payoff, with aborted days charged at this round's worst."""
    days = [eval_day(trainer, env, pair) for pair in pairs]
    units = trainer.agent_names
    cleared = [day for day in days if day["status"] == "cleared"]
    fleet = [fleet_payoff(day) for day in cleared]

    def by_unit(key):
        return {nm: (float(np.mean([day[key][nm] for day in cleared]))
                     if cleared else None)
                for nm in units}

    return {
        "metric": METRIC,
        "payoff_basis": PAYOFF_BASIS,
        "days": days,
        "aborted_days": len(days) - len(cleared),
        "mean_fleet_payoff": float(np.mean(fleet)) if fleet else -math.inf,
        "worst_case_mean_fleet_payoff": worst_case_mean(
            fleet, len(days) - len(cleared), len(days)),
        "median_fleet_payoff": float(np.median(fleet)) if fleet else -math.inf,
        "mean_payoff_by_unit": {
            nm: (float(np.mean([day["G_policy"][nm] for day in cleared]))
                 if cleared else None)
            for nm in units},
        "mean_settlement_cash_profit_by_unit": by_unit(
            "settlement_cash_profit"),
        "mean_terminal_inventory_value_by_unit": by_unit(
            "terminal_inventory_value"),
        "mean_degradation_cost_by_unit": by_unit("degradation_cost"),
        "mean_trading_periods_by_unit": by_unit("trading_periods"),
        "mean_charge_mwh_by_unit": by_unit("charge_mwh"),
        "mean_discharge_mwh_by_unit": by_unit("discharge_mwh"),
        "total_charge_mwh": (float(sum(day["charge_mwh"][nm]
                                      for day in cleared for nm in units))
                             if cleared else None),
        "total_discharge_mwh": (float(sum(day["discharge_mwh"][nm]
                                         for day in cleared for nm in units))
                                if cleared else None),
        "positive_days": int(sum(1 for value in fleet if value > 0)),
        "soc_min": (min(day["soc_min"][nm] for day in cleared for nm in units)
                    if cleared else None),
        "soc_max": (max(day["soc_max"][nm] for day in cleared for nm in units)
                    if cleared else None),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=ENV_NAME,
                        help="recorded split label; the v3 library is the source")
    parser.add_argument("--check", action="store_true",
                        help="print the frozen experiment and the day counts, "
                             "then exit without training")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--exposures", type=int,
                        help="exposures per training day, from the frozen config")
    parser.add_argument("--min-rounds", type=int)
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--train-days", type=int, default=0,
                        help="restrict to the first N train days; a smoke run, "
                             "not a formal launch")
    parser.add_argument("--validation-days", type=int, default=0,
                        help="restrict validation to the first N days; a smoke "
                             "run, not a formal launch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=300.0,
                        help="per-window solver limit, from the frozen config")
    args = parser.parse_args(argv)

    if args.check:
        experiment = DAV8DirectExperimentConfig()
        blocks = library_blocks()
        print(json.dumps({
            "experiment": experiment.as_dict(),
            "action_spec": ACTION_STORAGE_QUOTE_DIRECT.name,
            "obs_spec": "v7_12d",
            "train_days": len(train_days()),
            "validation_days": len(blocks["validation"]),
            "test_days": len(blocks["test"]),
            "holiday_days": len(blocks["holiday"]),
            "test_evaluated": False,
        }, indent=2, default=str))
        return 0

    missing = [name for name in ("seed", "exposures", "min_rounds",
                                 "max_rounds", "early_stop_patience", "run_id")
               if getattr(args, name) is None]
    if missing:
        parser.error("a launch needs " + ", ".join(
            "--" + name.replace("_", "-") for name in missing)
            + "; run --check for the configuration")

    problems = budget_problems(args.min_rounds, args.max_rounds,
                               args.exposures)
    if problems:
        print("refused: " + "; ".join(problems), file=sys.stderr)
        return 3

    run_dir = RUNS / args.run_id
    snap_dir = SNAPSHOTS / args.run_id
    populated = run_dir.exists() and any(run_dir.iterdir())
    if populated and not args.resume:
        print(f"refused: {run_dir} already exists", file=sys.stderr)
        return 3

    saved_manifest = {}
    if populated:
        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.exists():
            print(f"refused: {run_dir} has no run_manifest to resume from",
                  file=sys.stderr)
            return 3
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = [key for key, ok in resume_rule_checks(
            saved_manifest, args.early_stop_patience, args.min_rounds,
            args.max_rounds, args.exposures, args.max_episodes,
            args.seconds).items() if not ok]
        if mismatches:
            print("refused: the stop rule differs from the started run: "
                  + ", ".join(mismatches), file=sys.stderr)
            return 3
        saved_reward = saved_manifest.get("experiment", {}).get(
            "reward_version")
        if saved_reward != DAV8DirectExperimentConfig().reward_version:
            print("refused: the started run's reward version differs from the "
                  "current trainer; a settlement_v1 run cannot resume from "
                  "another basis", file=sys.stderr)
            return 3

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train = train_days()
    if args.train_days:
        train = train[:args.train_days]
    validation = block_days("validation")
    blocks = library_blocks()
    if args.validation_days:
        validation = validation[:args.validation_days]
    order_size = len(train)
    budget = episode_budget(order_size, args.exposures, args.max_episodes)

    # CUDA when the machine has it. The device is a launch property, so the
    # trainer is told rather than guessing; `train.log` records which one ran.
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        print(f"device: {device} ({torch.cuda.get_device_name(device)})",
              flush=True)
    else:
        print("device: cpu", flush=True)
    env = LocalDABiddingEnvDirect(seconds=args.seconds)
    trainer = DirectMATD3Trainer(env, DAV8DirectExperimentConfig(),
                                 device=device)
    run_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(
        json.dumps(trainer.experiment.as_dict(), sort_keys=True,
                   default=str).encode("utf-8")).hexdigest()

    evaluations: List[dict] = []
    resume_from = None
    if args.resume and (run_dir / "eval_history.json").exists():
        evaluations = json.loads(
            (run_dir / "eval_history.json").read_text(encoding="utf-8"))
    if args.resume and (run_dir / "checkpoints").is_dir():
        trainer.load(run_dir)
        resume_from = resume_position(trainer.episodes, order_size)
        evaluations = [row for row in evaluations
                       if int(row.get("round", 0))
                       <= resume_from["rounds_completed"]]

    manifest_provenance = {
        "run_id": args.run_id,
        "protocol": ENV_NAME,
        "algorithm": "direct_matd3",
        "selection_metric": METRIC,
        "payoff_basis": PAYOFF_BASIS,
        "reward_version": DAV8DirectExperimentConfig().reward_version,
        "split": args.split,
        "seed": args.seed,
        "exposures": args.exposures,
        "min_rounds": args.min_rounds,
        "max_rounds": args.max_rounds,
        "max_episodes": args.max_episodes,
        "early_stop_patience": args.early_stop_patience,
        "train_days": order_size,
        "formal_launch": not (args.train_days or args.validation_days),
        "validation_days": len(validation),
        "validation_days_total": len(blocks["validation"]),
        "validation_block": "never in replay",
        "test_days": len(blocks["test"]),
        "holiday_days": len(blocks["holiday"]),
        "test_evaluated": False,
        "holiday_evaluated": False,
        "config_sha256": config_hash,
        "experiment": trainer.experiment.as_dict(),
        "env": {"name": ENV_NAME, "blocks": N_BLOCKS,
                "seconds": args.seconds,
                "action_spec": env.action_spec.name},
        "code_revision": code_revision(),
        "started": saved_manifest.get("started") or now(),
        "stopped": None,
        "best": saved_manifest.get("best") or {
            "value": -math.inf, "aborted_days": math.inf, "round": -1,
            "checkpoint": ""},
        "resume": {"resumed": bool(resume_from),
                   "from_episode": (resume_from or {}).get("resume_episode")},
    }
    write_json(run_dir / "run_manifest.json", manifest_provenance)

    best = dict(manifest_provenance["best"])
    episode = trainer.episodes
    rounds = completed_rounds(episode, order_size)
    stop_reason = None
    aborted_days = 0
    unproven_days = 0
    consecutive_clearing_failures = 0
    started = time.monotonic()
    episode_fields = ["episode", "round", "status", "failure", "pair_id",
                      "payoff_fleet_cny", "critic_loss", "actor_loss",
                      "updates", "total_steps",
                      "gap_solved_blocks", "price_retried_blocks",
                      "settlement_cash_profit_fleet_cny",
                      "terminal_inventory_fleet_cny",
                      "degradation_fleet_cny",
                      "raw_lmp_counterfactual_fleet_cny",
                      "trading_periods_fleet"]
    legs = trainer.action_spec.action_names
    for nm in trainer.agent_names:
        episode_fields += [f"reward_{nm}", f"soc_end_{nm}",
                           f"charge_mwh_{nm}", f"discharge_mwh_{nm}"]
        episode_fields += [f"quote_{leg}_{nm}" for leg in legs]

    with (run_dir / "train.log").open(
            "a", encoding="utf-8") as log_file, DirectTensorBoard(run_dir) as tb:
        def log(message: str) -> None:
            log_file.write(f"{now()} {message}\n")
            log_file.flush()

        def write_episode(row: dict) -> None:
            with (run_dir / "episodes.csv").open(
                    "a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=episode_fields)
                if handle.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)

        log(f"start seed={args.seed} episode={episode}/{budget} "
            f"rounds={rounds}/{args.max_rounds} metric={METRIC} "
            f"device={trainer.device}")
        if device.startswith("cuda"):
            vram = torch.cuda.get_device_properties(device).total_memory
            log(f"device {device} {torch.cuda.get_device_name(device)} "
                f"{vram / 1024 ** 3:.2f} GB")
        while True:
            order = list(train)
            random.Random(args.seed * 1000 + rounds + 1).shuffle(order)
            start = (resume_from["resume_episode"] % order_size
                     if resume_from else 0)
            for pair in order[start:]:
                if trainer.episodes >= budget:
                    break
                try:
                    out = trainer.train_day(env, pair)
                except EpisodeClearingError as error:
                    episode = trainer.episodes
                    consecutive_clearing_failures += 1
                    aborted_days += 1
                    unproven_days += int(
                        error.failure_code == "CLEAR_UNPROVEN")
                    write_episode({
                        "episode": episode, "round": rounds,
                        "status": "aborted", "failure": str(error),
                        "pair_id": f"{pair['load_date']}|{pair['price_date']}",
                        "payoff_fleet_cny": "", "updates": trainer.updates,
                        "total_steps": trainer.total_steps,
                        "gap_solved_blocks": env.gap_solved_blocks,
                        "price_retried_blocks": env.price_retried_blocks})
                    tb.log_abort(trainer.total_steps,
                                 unproven_total=unproven_days,
                                 aborted_total=aborted_days,
                                 rss_mb=resident_mb())
                    tb.flush()
                    log(f"ep {episode}/{budget} r{rounds} aborted: {error} "
                        f"({consecutive_clearing_failures} consecutive)")
                    if consecutive_clearing_failures >= 3:
                        raise RuntimeError(
                            "three consecutive clearing failures; training "
                            "stops") from error
                    continue
                consecutive_clearing_failures = 0
                episode = trainer.episodes
                row = {"episode": episode, "round": rounds, "status": "cleared",
                       "failure": "", "pair_id": out["pair_id"],
                       "payoff_fleet_cny": float(
                           sum(sum(values) for values in
                               out["per_block"].values())
                           * trainer.experiment.fixed_scale),
                       "settlement_cash_profit_fleet_cny": float(
                           sum(out["settlement_cash_profit"].values())),
                       "terminal_inventory_fleet_cny": float(
                           sum(out["terminal_inventory_value"].values())),
                       "degradation_fleet_cny": float(
                           sum(out["degradation_cost"].values())),
                       "raw_lmp_counterfactual_fleet_cny": float(
                           sum(out["raw_lmp_counterfactual_profit"].values())),
                       "trading_periods_fleet": int(
                           sum(out["trading_periods"].values())),
                       "critic_loss": out["critic_loss"],
                       "actor_loss": out["actor_loss"],
                       "updates": trainer.updates,
                       "total_steps": trainer.total_steps,
                       "gap_solved_blocks": env.gap_solved_blocks,
                       "price_retried_blocks": env.price_retried_blocks}
                for nm, values in out["per_block"].items():
                    row[f"reward_{nm}"] = float(np.sum(values))
                    row[f"soc_end_{nm}"] = out["soc_end"][nm]
                    row[f"charge_mwh_{nm}"] = out["charge_mwh"][nm]
                    row[f"discharge_mwh_{nm}"] = out["discharge_mwh"][nm]
                    for leg, value in zip(legs, out["mean_quotes"][nm]):
                        row[f"quote_{leg}_{nm}"] = float(value)
                write_episode(row)
                with (run_dir / "quote_diagnostics.jsonl").open(
                        "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "episode": episode, "round": rounds,
                        "pair_id": out["pair_id"],
                        "blocks": out["quote_diagnostics"]}) + "\n")
                tb.log_episode(trainer.total_steps, out, trainer=trainer,
                               seconds=out["clearing_seconds"],
                               unproven_total=unproven_days,
                               aborted_total=aborted_days,
                               rss_mb=resident_mb())
                tb.flush()
                log(f"ep {episode}/{budget} r{rounds} {out['pair_id']} "
                    f"payoff={row['payoff_fleet_cny']:.1f}")
            resume_from = None
            round_idx = completed_rounds(episode, order_size)
            if round_idx == rounds:
                stop_reason = "budget" if episode >= budget else "partial_round"
                break
            validation_started = time.monotonic()
            validation_rows = evaluate(trainer, env, validation)
            tb.log_validation(trainer.total_steps, validation_rows,
                              seconds=time.monotonic() - validation_started)
            tb.flush()
            validation_rows.update({"round": round_idx, "episode": episode,
                                    "timestamp": now()})
            evaluations.append(validation_rows)
            write_json(run_dir / "eval_history.json", evaluations)
            checkpoint = trainer.save(
                run_dir, level="resume", dataset=ENV_NAME, seed=args.seed,
                config_hash_value=config_hash, code_revision=code_revision(),
                exposure_log=str(run_dir / "exposure.json"),
                eval_provenance=str(run_dir / "eval_history.json"))
            write_json(snap_dir / f"round_{round_idx:03d}.json",
                       {"round": round_idx, "episode": episode,
                        "checkpoint": str(checkpoint),
                        "validation": validation_rows,
                        "timestamp": now()})
            log(f"val r{round_idx}: mean fleet payoff="
                f"{validation_rows['mean_fleet_payoff']:.1f}")
            candidate = {
                "value": validation_rows["mean_fleet_payoff"],
                "aborted_days": validation_rows["aborted_days"],
                "worst_case_mean_fleet_payoff":
                    validation_rows["worst_case_mean_fleet_payoff"]}
            if selection_key(candidate) < selection_key(best):
                best = {
                    "value": candidate["value"],
                    "aborted_days": candidate["aborted_days"],
                    "worst_case_mean_fleet_payoff":
                        candidate["worst_case_mean_fleet_payoff"],
                    "round": round_idx,
                    "checkpoint": str(trainer.save(
                        run_dir / "best", level="resume",
                        dataset=ENV_NAME, seed=args.seed,
                        config_hash_value=config_hash,
                        code_revision=code_revision(),
                        exposure_log=str(run_dir / "best/exposure.json"),
                        eval_provenance=str(
                            run_dir / "eval_history.json")))}
                log(f"new best payoff={best['value']:.1f} "
                    f"worst-case={best['worst_case_mean_fleet_payoff']:.1f} "
                    f"aborted={best['aborted_days']} round={round_idx}")
            rounds = round_idx
            if should_early_stop(round_idx, evaluations,
                                 args.early_stop_patience, args.min_rounds):
                stop_reason = "early_stop"
                break
            if round_cap_reached(round_idx, args.max_rounds):
                stop_reason = "max_rounds"
                break

        final = trainer.save(
            run_dir / "final", level="bundle", dataset=ENV_NAME,
            seed=args.seed, config_hash_value=config_hash,
            data=bundle_data(),
            code_revision=code_revision(),
            exposure_log=str(run_dir / "final/exposure.json"),
            eval_provenance=str(run_dir / "eval_history.json"))
        manifest_provenance.update({
            "stopped": now(),
            "stop_reason": stop_reason,
            "episodes": episode,
            "aborted_days": aborted_days,
            "rounds_completed": completed_rounds(episode, order_size),
            "elapsed_seconds": time.monotonic() - started,
            "best": best,
            "final_checkpoint": str(final),
        })
        write_json(run_dir / "run_manifest.json", manifest_provenance)
        log(f"stop {stop_reason} episodes={episode} aborted={aborted_days} "
            f"best={best['value']:.1f}")
    print(json.dumps({"run_dir": str(run_dir), "episodes": episode,
                      "stop_reason": stop_reason, "best": best},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
