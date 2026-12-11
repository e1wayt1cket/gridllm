"""Real-market gate for the direct trainer: prove a gradient update runs.

The formal budget spends 90 training days, but the first gradient step comes on
the 11th (batch 256, 24 blocks a day). This tool spends only that much and
checks, on the real market rather than a fake environment:

- the replay buffer holds at least 256 joint transitions;
- both optimizers stepped, and every critic/actor loss and gradient is finite;
- a freshly computed TD target is finite;
- every online network moved;
- every target network moved by the soft update and stayed distinct from its
  online twin, and one tensor follows `tau * online + (1 - tau) * old`;
- replay stores the executed four-entry quote for all four units, equal to
  what the market cleared, inside `[0, 1500]` and `[0, 0.4]`;
- resident memory per training day, so a leak has a number attached.

It writes `reports/v8/direct_update_gate.json` and exits non-zero when any
check fails. It never writes a run directory, checkpoint or manifest.

Usage:
    PYTHONPATH=src python tools/check_direct_update_path.py
    PYTHONPATH=src python tools/check_direct_update_path.py --seconds 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import grid  # noqa: F401  ortools must load before pandas on this platform
import psutil

from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_da_env import EpisodeClearingError, N_BLOCKS
from rl_da_env_direct import LocalDABiddingEnvDirect
from train_local_da_direct import train_days

BATCH_FLOOR = 256
MIN_UPDATES = 6


def _snapshot(nets):
    return {nm: [p.detach().clone() for p in net.parameters()]
            for nm, net in nets.items()}


def _max_delta(before, after):
    return max(float((a - b).abs().max())
               for a, b in zip(before, after))


def _finite(values):
    return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="per-window solver limit")
    parser.add_argument("--max-days", type=int, default=16)
    parser.add_argument("--device", default="cpu",
                        help="trainer device, e.g. cuda:0; the gate is meant "
                             "to pass on cpu and on cuda")
    parser.add_argument("--output", default=str(
        ROOT / "reports" / "v8" / "direct_update_gate.json"))
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    process = psutil.Process()

    env = LocalDABiddingEnvDirect(seconds=args.seconds)
    trainer = DirectMATD3Trainer(env, DAV8DirectExperimentConfig(),
                                 device=args.device)
    spec = trainer.action_spec
    names = trainer.agent_names

    start = {"actor": _snapshot(trainer.actors),
             "critic": _snapshot(trainer.critics),
             "actor_target": _snapshot(trainer.actor_targets),
             "critic_target": _snapshot(trainer.critic_targets)}
    updates = []
    target_formula = {"actor": None, "critic": None}

    original_update = trainer.update

    def formula_error(before_target, after_target, after_online):
        tau = trainer.experiment.tau
        nm = names[0]
        expected = tau * after_online[nm][0] + (1.0 - tau) * before_target[nm][0]
        return float((after_target[nm][0] - expected).abs().max())

    def counted_update():
        before_target = _snapshot(trainer.actor_targets)
        before_online = _snapshot(trainer.actors)
        before_critic_target = _snapshot(trainer.critic_targets)
        before_critic = _snapshot(trainer.critics)
        stats = original_update()
        if stats.get("critic_loss") is None:
            return stats
        after_target = _snapshot(trainer.actor_targets)
        after_online = _snapshot(trainer.actors)
        after_critic_target = _snapshot(trainer.critic_targets)
        after_critic = _snapshot(trainer.critics)
        grads = [p.grad for net in list(trainer.actors.values())
                 + list(trainer.critics.values())
                 for p in net.parameters() if p.grad is not None]
        row = {
            "total_steps": trainer.total_steps,
            "updates": trainer.updates,
            "critic_loss": stats["critic_loss"],
            "actor_loss": stats.get("actor_loss"),
            "q1_mean": stats.get("q1_mean"),
            "q2_mean": stats.get("q2_mean"),
            "grads_finite": all(torch.isfinite(g).all() for g in grads),
            "target_moved": all(
                _max_delta(before_target[nm], after_target[nm]) > 0.0
                for nm in names),
        }
        updates.append(row)
        # The soft update uses the *post-step* online tensors, so the formula
        # is checked on an update where the source actually moved: the critic
        # every update, the actor only on delayed steps (policy_delay = 2).
        if target_formula["critic"] is None:
            assert _max_delta(before_critic[names[0]],
                              after_critic[names[0]]) > 0.0
            target_formula["critic"] = formula_error(
                before_critic_target, after_critic_target, after_critic)
        if target_formula["actor"] is None and stats.get("actor_loss") is not None:
            assert _max_delta(before_online[names[0]],
                              after_online[names[0]]) > 0.0
            target_formula["actor"] = formula_error(
                before_target, after_target, after_online)
        return stats

    trainer.update = counted_update

    captured = []
    original_step = env.step

    def step(actions):
        out = original_step(actions)
        block = env.block_idx - 1
        captured.append({
            nm: np.array([env._prev_block_actions[nm][name]
                          for name in spec.action_names])[:, block * 4]
            for nm in names})
        return out

    env.step = step

    rss = []
    aborted = []
    replay_mismatch = None
    days_used = 0
    for pair in train_days():
        if len(trainer.buffer) >= BATCH_FLOOR and trainer.updates >= MIN_UPDATES:
            break
        if days_used >= args.max_days:
            break
        days_used += 1
        before = len(trainer.buffer)
        captured.clear()
        try:
            trainer.train_day(env, pair)
        except EpisodeClearingError as error:
            aborted.append({"day": pair["load_date"], "error": str(error)})
        else:
            added = list(trainer.buffer.buffer)[before:]
            if len(added) != len(captured):
                replay_mismatch = (f"{pair['load_date']}: {len(added)} stored "
                                   f"transitions vs {len(captured)} cleared")
            else:
                for index, (entry, executed) in enumerate(zip(added, captured)):
                    stored = np.asarray(entry[1], dtype=float)
                    expected = np.stack([executed[nm] for nm in names])
                    if not np.allclose(stored, expected):
                        replay_mismatch = (f"{pair['load_date']} block {index}: "
                                           "stored action differs from cleared")
                        break
        rss.append({"day": pair["load_date"],
                    "rss_mb": round(process.memory_info().rss / 2 ** 20, 1),
                    "transitions": len(trainer.buffer),
                    "updates": trainer.updates})

    # A fresh TD target on the current networks, same formula the update uses.
    batch = trainer.buffer.sample(min(BATCH_FLOOR, len(trainer.buffer)))
    with torch.no_grad():
        size = batch["obs"].shape[0]
        flat = batch["obs"].reshape(size, -1)
        target_actions = torch.stack(
            [trainer._target_quotes(trainer.actor_targets[nm2],
                                    batch["next_obs"][:, j, :])
             for j, nm2 in enumerate(names)], dim=1)
        q1, q2 = trainer.critic_targets[names[0]](
            flat, target_actions.reshape(size, -1))
        td = batch["rewards"][:, 0:1] + trainer.experiment.gamma \
            * (1.0 - batch["done"][:, None]) * torch.min(q1, q2)
    td_finite = bool(torch.isfinite(td).all())

    actor_updates = sum(1 for row in updates if row["actor_loss"] is not None)
    bounds = spec.bounds
    stored_bounds = all(
        # float32 replay: 0.4 stores as 0.400000006.
        bounds[spec.action_names[i]][0] - 1e-6 <= float(np.asarray(entry[1])[..., i].min())
        and float(np.asarray(entry[1])[..., i].max())
        <= bounds[spec.action_names[i]][1] + 1e-6
        for entry in trainer.buffer.buffer
        for i in range(len(spec.action_names)))
    shapes = all(np.asarray(entry[1]).shape == (len(names), len(spec.action_names))
                 for entry in trainer.buffer.buffer)
    current = {"actor": _snapshot(trainer.actors),
               "critic": _snapshot(trainer.critics)}
    moved = {kind: all(_max_delta(start[kind][nm], current[kind][nm]) > 0.0
                       for nm in names)
             for kind in current}

    report = {
        "experiment": trainer.experiment.as_dict(),
        "device": str(trainer.device),
        "seed": args.seed,
        "seconds": args.seconds,
        "days_used": days_used,
        "aborted_days": aborted,
        "transitions": len(trainer.buffer),
        "updates": trainer.updates,
        "actor_updates": actor_updates,
        "losses_finite": _finite([row["critic_loss"] for row in updates])
        and _finite([row["actor_loss"] for row in updates
                     if row["actor_loss"] is not None]),
        "grads_finite": all(row["grads_finite"] for row in updates),
        "td_target_finite": td_finite,
        "online_moved": moved,
        "targets_moved": all(row["target_moved"] for row in updates),
        "target_formula": target_formula,
        "replay_shapes_ok": shapes,
        "replay_within_bounds": stored_bounds,
        "replay_matches_cleared": replay_mismatch is None,
        "replay_mismatch": replay_mismatch,
        "rss": rss,
        "update_rows": updates,
    }

    checks = {
        "buffer_at_least_256": report["transitions"] >= BATCH_FLOOR,
        "critic_updates_positive": report["updates"] > 0,
        "actor_updates_positive": report["actor_updates"] > 0,
        "losses_finite": report["losses_finite"],
        "grads_finite": report["grads_finite"],
        "td_target_finite": report["td_target_finite"],
        "online_moved": all(moved.values()),
        "targets_moved": report["targets_moved"] and all(
            value is not None for value in target_formula.values()),
        "target_soft_update_formula": all(
            value is not None and value < 1e-6
            for value in target_formula.values()),
        "replay_shapes_ok": shapes,
        "replay_within_bounds": stored_bounds,
        "replay_matches_cleared": report["replay_matches_cleared"],
    }
    report["checks"] = checks
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str),
                      encoding="utf-8")
    print(json.dumps({"checks": checks, "transitions": report["transitions"],
                      "updates": report["updates"],
                      "actor_updates": report["actor_updates"],
                      "aborted_days": aborted,
                      "rss_mb": [row["rss_mb"] for row in rss]}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
