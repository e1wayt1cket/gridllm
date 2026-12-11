"""Measure whether the v8 critic can order adjacent quotes by cleared value.

Two questions, measured apart:

* **signal** -- the cleared one-block differential reward of a quote
  `q` in {325, 375, 484} against the 375 reference arm, on states reached by
  the reference arm. A differential that never reaches the hinge floor
  (`advantage_hinge_delta`, 0.10 in reward-scaled units) cannot be activated
  by any critic, however accurate.
* **fit** -- a critic of the trainer's own architecture, fitted to those
  cleared differentials on training days and scored on held-out training
  days. It measures whether the function is learnable from the reward, not
  what a TD-trained critic will do; that needs a training run.

The probe replaces one agent's quote and leaves every other agent at 375, as
the hinge does, so the cleared difference is that agent's alone. It holds the
state fixed: the SOC is the reference walk's, and the observation is the one
the environment produced there. The probe block is skipped because it records
prices without changing state.

Run: PYTHONPATH=src python tools/diagnose_critic_quotes_v8.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from local_da_audit import SCREEN
from local_da_days import load_pair, train_pairs
from local_da_days_v8 import window_day_v8
from rl_bidding import CentralizedCritic
from rl_da_env import BLOCK_SIZE, ROLL_HORIZON, block_payoffs
from rl_da_env_v8 import (GAP_TOLERANCE, LocalDABiddingEnvV8,
                          clear_window_v8)
from rl_spec_v8 import REWARD_REFERENCE_QUOTE

REFERENCE = np.asarray(REWARD_REFERENCE_QUOTE, dtype=float)
QUOTES = (325.0, 375.0, 484.0)
PAIRS = ((325.0, 375.0), (375.0, 484.0), (325.0, 484.0))
FLOOR = 0.10  #: the frozen hinge floor in reward-scaled units
SCALE = 100.0  #: the frozen reward scale
TOLERANCE = 1e-3  #: 0.1 CNY; smaller differences are treated as ties
OUT = Path("reports/v8/critic_diagnostic/critic_quote_order_v8.json")


def quote_for(q: float) -> np.ndarray:
    """The reference arm with its discharge price set to `q`."""
    quote = REFERENCE.copy()
    quote[2] = float(q)
    return quote


def joint_action(index: int, q: float, n_agents: int) -> np.ndarray:
    """Every agent at the reference except `index`, which posts `q`."""
    return np.concatenate([quote_for(q) if j == index else REFERENCE
                           for j in range(n_agents)])


def walk_states(pair: dict, blocks: list[int], *,
                seconds: float) -> tuple[list[dict], list[str]]:
    """Reference-arm states before each sampled block."""
    env = LocalDABiddingEnvV8(seconds=seconds)
    # The probe records prices at block 11 without touching the state; skipping
    # it keeps the walk's clears to the ones that move SOC and history.
    env.probe_block = lambda block=None: {"skipped": True}
    obs = env.reset(pair)
    names = list(env.agent_names)
    wanted = set(blocks)
    last = max(blocks)
    states = []
    for block in range(last + 1):
        if block in wanted:
            states.append({
                "block": block,
                "obs": {nm: np.asarray(obs[nm], dtype=float).copy()
                        for nm in names},
                "soc": {nm: float(env.prev_soc[nm]) for nm in names},
            })
        if block == last:
            break
        obs, _, done, _ = env.step({nm: REFERENCE.copy() for nm in names})
        if done:
            break
    return states, names


def settled(pair: dict, block: int, soc: dict, quotes: dict,
            *, seconds: float) -> dict | None:
    """The committed block's per-unit economic payoff under `quotes`."""
    t_start = block * BLOCK_SIZE
    n_commit = min(BLOCK_SIZE, 96 - t_start)
    t_end = min(t_start + ROLL_HORIZON, 96)
    try:
        day = window_day_v8(pair, t_start, t_end, soc=soc, quotes=quotes)
        result = clear_window_v8(day, seconds=seconds,
                                 gap_tolerance=GAP_TOLERANCE)
    except Exception:
        return None
    if result["failure"] is not None:
        return None
    payoffs = block_payoffs(day, result["dispatch"],
                            result["pricing"]["lmp_cny_mwh"], n_commit)
    return {nm: float(row["economic_payoff_cny"])
            for nm, row in payoffs.items()}


def collect_day(pair: dict, blocks: list[int], *, seconds: float) -> dict:
    """One day's states and the cleared differentials at each."""
    states, names = walk_states(pair, blocks, seconds=seconds)
    rows, clears, failures = [], 0, 0
    for state in states:
        base = settled(pair, state["block"], state["soc"],
                       {nm: REFERENCE.copy() for nm in names},
                       seconds=seconds)
        clears += 1
        if base is None:
            failures += 1
            continue
        obs_flat = np.concatenate([state["obs"][nm] for nm in names])
        for i, name in enumerate(names):
            for q in QUOTES:
                vector = joint_action(i, q, len(names))
                if q == REFERENCE[2]:
                    payoff = base[name]
                else:
                    got = settled(pair, state["block"], state["soc"],
                                  {nm: vector[4 * j:4 * j + 4]
                                   for j, nm in enumerate(names)},
                                  seconds=seconds)
                    clears += 1
                    if got is None:
                        failures += 1
                        continue
                    payoff = got[name]
                rows.append({"day": pair["load_date"],
                             "block": state["block"], "agent": name,
                             "quote": float(q), "obs": obs_flat,
                             "act": vector,
                             "target": (payoff - base[name]) / SCALE})
    return {"date": pair["load_date"], "rows": rows, "clears": clears,
            "failures": failures}


def pair_metrics(actual: dict[float, np.ndarray],
                 predicted: dict[float, np.ndarray], lo: float, hi: float,
                 tolerance: float = TOLERANCE) -> dict:
    """Sign agreement and separation for one quote pair, over states."""
    gap = actual[hi] - actual[lo]
    gap_q = predicted[hi] - predicted[lo]
    usable = np.abs(gap) > tolerance
    n = int(usable.sum())
    if n == 0:
        return {"n": 0, "accuracy": None, "separation": None,
                "tie_false_positive": None}
    agree = int((np.sign(gap[usable]) == np.sign(gap_q[usable])).sum())
    ties = ~usable
    return {"n": n, "accuracy": agree / n,
            # A difference where the clearing shows none is a fabricated
            # advantage; it matters as much as the ordering itself.
            "tie_false_positive": (float(
                np.mean(np.abs(gap_q[ties]) > tolerance))
                if ties.any() else None),
            "separation": float(np.mean(np.abs(gap_q[usable]))
                                / np.mean(np.abs(gap[usable])))}


def sign_agreement(actual: dict[float, np.ndarray],
                   predicted: dict[float, np.ndarray],
                   tolerance: float = TOLERANCE,
                   twin_gap: np.ndarray | None = None) -> dict:
    """Everything the report needs for one agent's three-point curve."""
    report = {f"{lo:g}_vs_{hi:g}": pair_metrics(actual, predicted, lo, hi,
                                                tolerance)
              for lo, hi in PAIRS}
    stacked_a = np.stack([actual[q] for q in QUOTES])
    stacked_q = np.stack([predicted[q] for q in QUOTES])
    if stacked_a.size == 0:
        report.update({"rank": {"n": 0, "accuracy": None}, "rmse": None,
                       "actual_std": None, "above_floor_fraction": None})
        return report
    spread = stacked_a.max(axis=0) - stacked_a.min(axis=0)
    usable = spread > tolerance
    report["rank"] = {
        "n": int(usable.sum()),
        "accuracy": (float((stacked_a.argmax(axis=0)
                            == stacked_q.argmax(axis=0))[usable].mean())
                     if usable.any() else None),
    }
    report["rmse"] = float(np.sqrt(np.mean((stacked_a - stacked_q) ** 2)))
    report["actual_std"] = float(np.std(stacked_a))
    report["above_floor_fraction"] = float(
        np.mean(np.abs(stacked_a) >= FLOOR))
    if twin_gap is not None and twin_gap.size:
        report["twin_gap_mean"] = float(np.mean(twin_gap))
        report["twin_gap_p90"] = float(np.quantile(twin_gap, 0.9))
    return report


def fit_critic(rows: list[dict], select: list[dict], *, seed: int,
               n_agents: int, obs_dim: int, act_dim: int,
               epochs: int = 400, batch: int = 128) -> tuple:
    torch.manual_seed(seed)
    net = CentralizedCritic(n_agents, obs_dim, act_dim)
    opt = optim.Adam(net.parameters(), lr=1e-3)

    def tensors(items):
        return (torch.as_tensor(np.stack([r["obs"] for r in items]),
                                dtype=torch.float32),
                torch.as_tensor(np.stack([r["act"] for r in items]),
                                dtype=torch.float32),
                torch.as_tensor([r["target"] for r in items],
                                dtype=torch.float32).unsqueeze(1))

    x, a, y = tensors(rows)
    xs, as_, ys = tensors(select or rows)
    best_loss, best_state = float("inf"), None
    for _ in range(epochs):
        perm = torch.randperm(len(rows))
        for start in range(0, len(rows), batch):
            idx = perm[start:start + batch]
            q1, q2 = net(x[idx], a[idx])
            loss = (nn.functional.mse_loss(q1, y[idx])
                    + nn.functional.mse_loss(q2, y[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            q1, q2 = net(xs, as_)
            select_loss = float(torch.minimum(q1, q2).sub(ys).pow(2).mean())
        if select_loss < best_loss:
            best_loss = select_loss
            best_state = {k: v.detach().clone()
                          for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, best_loss


def predict(net, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The conservative Q and the twin gap the hinge floor is built from."""
    with torch.no_grad():
        q1, q2 = net(torch.as_tensor(np.stack([r["obs"] for r in rows]),
                                     dtype=torch.float32),
                     torch.as_tensor(np.stack([r["act"] for r in rows]),
                                     dtype=torch.float32))
    return (torch.minimum(q1, q2).squeeze(1).numpy(),
            (q1 - q2).abs().squeeze(1).numpy())


def curves(rows: list[dict], values: np.ndarray) -> tuple[dict, dict]:
    """The three-quote curves per (day, block), actual and predicted.

    A state missing any quote is dropped: its curve cannot be ordered.
    """
    target = {(r["day"], r["block"], r["quote"]): r["target"] for r in rows}
    predicted_all = {(r["day"], r["block"], r["quote"]): float(v)
                     for r, v in zip(rows, values)}
    keys = [(d, b) for d, b in sorted({(r["day"], r["block"]) for r in rows})
            if all((d, b, q) in target for q in QUOTES)]
    actual = {q: np.array([target[(d, b, q)] for d, b in keys])
              for q in QUOTES}
    predicted = {q: np.array([predicted_all[(d, b, q)] for d, b in keys])
                 for q in QUOTES}
    return actual, predicted


def split_days(dates: list[str], fit: int, select: int, holdout: int,
               seed: int) -> tuple[list[str], list[str], list[str]]:
    pool = list(dates)
    random.Random(seed).shuffle(pool)
    if len(pool) < fit + select + holdout:
        raise ValueError(f"{len(pool)} days cannot supply {fit}+{select}+"
                         f"{holdout}; lower the day counts")
    return (pool[:fit], pool[fit:fit + select],
            pool[fit + select:fit + select + holdout])


def diagnose(dates: list[str], blocks: list[int], *, seconds: float,
             fit_days: int, select_days: int, holdout_days: int,
             seed: int = 123) -> dict:
    fit_set, select_set, holdout_set = split_days(
        dates, fit_days, select_days, holdout_days, seed)
    days = {}
    for date in fit_set + select_set + holdout_set:
        pair = load_pair(date)
        try:
            days[date] = collect_day(pair, blocks, seconds=seconds)
        except Exception as exc:  # a day that cannot walk is evidence
            days[date] = {"date": date, "rows": [], "clears": 0,
                          "failures": 1,
                          "error": f"{type(exc).__name__}: {exc}"}
    rows = [r for d in days.values() for r in d["rows"]]
    if not rows:
        raise RuntimeError("no cleared rows; every sampled day failed")
    names = sorted({r["agent"] for r in rows})
    n_agents = len(names)
    obs_dim = rows[0]["obs"].size // n_agents
    act_dim = rows[0]["act"].size // n_agents

    def subset(dates_, name=None):
        return [r for r in rows if r["day"] in dates_
                and (name is None or r["agent"] == name)]

    reports = {}
    for name in names:
        fit_rows = subset(fit_set, name)
        select_rows = subset(select_set, name)
        hold_rows = subset(holdout_set, name)
        if not fit_rows or not hold_rows:
            reports[name] = {"fit_rows": len(fit_rows),
                             "holdout_rows": len(hold_rows),
                             "error": "no usable rows on one side of the "
                                      "split"}
            continue
        per_seed = []
        for s in range(3):
            net, select_loss = fit_critic(
                fit_rows, select_rows, seed=seed + s, n_agents=n_agents,
                obs_dim=obs_dim, act_dim=act_dim)
            values, gap = predict(net, hold_rows)
            actual, predicted = curves(hold_rows, values)
            metric = sign_agreement(actual, predicted, twin_gap=gap)
            metric["select_loss"] = select_loss
            per_seed.append(metric)
        reports[name] = per_seed

    signal = {}
    for lo, hi in PAIRS:
        gaps = []
        for name in names:
            hold = subset(holdout_set, name)
            index = {(r["day"], r["block"], r["quote"]): r["target"]
                     for r in hold}
            for key in {(r["day"], r["block"]) for r in hold}:
                if (key[0], key[1], hi) in index \
                        and (key[0], key[1], lo) in index:
                    gaps.append(index[(key[0], key[1], hi)]
                                - index[(key[0], key[1], lo)])
        gaps = np.asarray(gaps)
        signal[f"{lo:g}_vs_{hi:g}"] = {
            "n": int(gaps.size),
            "median_abs": (float(np.median(np.abs(gaps)))
                           if gaps.size else None),
            "p90_abs": (float(np.quantile(np.abs(gaps), 0.9))
                        if gaps.size else None),
            "max_abs": float(np.max(np.abs(gaps))) if gaps.size else None,
            "above_floor_fraction": (float(np.mean(np.abs(gaps) >= FLOOR))
                                     if gaps.size else None),
        }
    return {
        "screen": str(SCREEN),
        "dates": {"fit": fit_set, "select": select_set,
                  "holdout": holdout_set},
        "blocks": blocks, "quotes": list(QUOTES), "floor": FLOOR,
        "scale": SCALE, "tolerance": TOLERANCE,
        "states": len({(r["day"], r["block"]) for r in rows}),
        "clears": sum(d["clears"] for d in days.values()),
        "failed_days": {k: v.get("error", "clears failed")
                        for k, v in days.items() if not v["rows"]},
        "signal": signal, "fit": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-days", type=int, default=16)
    parser.add_argument("--select-days", type=int, default=4)
    parser.add_argument("--holdout-days", type=int, default=4)
    parser.add_argument("--blocks", type=int, nargs="+",
                        default=[2, 5, 8, 11, 14, 17, 20])
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dates = [row["load_date"] for row in train_pairs(SCREEN)[0]]
    report = diagnose(dates, args.blocks, seconds=args.seconds,
                      fit_days=args.fit_days, select_days=args.select_days,
                      holdout_days=args.holdout_days)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"states": report["states"],
                      "clears": report["clears"],
                      "signal": report["signal"],
                      "fit": report["fit"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
