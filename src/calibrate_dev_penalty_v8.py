"""Re-derive the deviation weight for the v8 dense box by measurement.

The v8 map's normaliser is `(150, 0.4, 900, 0.4)`, so a v5-selected weight
describes a different regularizer: the discharge leg's denominator triples and
the anchor's dimensionless deviation moves to a different scale. This measures
the v8 map's own anchor against the v8 economic term on one fixed day with no
learning, and leaves the selection to the frozen rule
`calibrate_dev_penalty_v7.select_v7`.

The two arms stay separate, as D4 requires: the economic term is the advantage
hinge against the **fixed 375 reference**, while the anchor still pulls toward
**truthful**. Measuring the anchor against the truthful arm would report the
share of a gradient the trainer never takes.

The actor and critic are untrained here, exactly as in the v7 calibration; what
is measured is the ratio of the two terms' gradients at the initial policy, not
a trained policy's behaviour.

Nothing here clears a market and nothing computes a profit.
"""

from __future__ import annotations

import numpy as np
import torch

from calibrate_dev_penalty import CORNER_TOLERANCE, LAMBDA_GRID, PROBE_STEPS
from calibrate_dev_penalty_v7 import HINGE_SAMPLES, select_v7
from da_quote_map_v8 import (DENSE_BOX_HIGH, TRUTHFUL, anchor_deviation,
                             forward_policy_v8)
from local_da_audit import SCREEN  #: the one screen definition
from local_da_days import load_pair, train_pairs
from rl_da_env_v8 import LocalDABiddingEnvV8
from rl_da_gate_v8 import DAGateTrainerV8, DAV8ExperimentConfig
from rl_spec_v8 import REWARD_REFERENCE_QUOTE

BOX = np.asarray(DENSE_BOX_HIGH, dtype=float)
TRUTH = np.asarray(TRUTHFUL, dtype=float)


def _fixed_setup(seed=123):
    """One v8 training day and its initial observations, identical per weight."""
    pair = load_pair(train_pairs(SCREEN)[0][0]["load_date"])
    env = LocalDABiddingEnvV8()
    np.random.seed(seed)
    obs = env.reset(pair)
    states = np.stack([obs[name] for name in env.agent_names])
    return env, torch.as_tensor(states, dtype=torch.float32)


def _policy_quotes(trainer, states, index, *, train):
    """The v8 quotes one actor emits for its own observation row."""
    out = trainer.actors[trainer.agent_names[index]](states[index:index + 1])
    return forward_policy_v8(out, train=train)["quotes"]


def _joint_econ_and_anchor(trainer, states, index, lam):
    """The trainer's economic term and the v8 anchor, for one actor."""
    out = trainer.actors[trainer.agent_names[index]](states[index:index + 1])
    critic = trainer.critics[trainer.agent_names[index]]
    flat = states.reshape(1, -1)
    config = trainer.experiment
    econ_terms, anchor_terms = [], []
    for _ in range(HINGE_SAMPLES):
        sampled = forward_policy_v8(out, train=True)
        quotes = sampled["quotes"]
        joint = torch.stack(
            [quotes if j == index
             else _policy_quotes(trainer, states, j, train=True)
             for j in range(len(trainer.agent_names))], dim=1)
        q1, q2 = critic(flat, joint.reshape(1, -1))
        q_policy = torch.min(q1, q2)
        if config.advantage_hinge_delta > 0.0:
            with torch.no_grad():
                reference = joint.clone()
                reference[:, index, :] = torch.as_tensor(
                    REWARD_REFERENCE_QUOTE, dtype=joint.dtype,
                    device=joint.device)
                rq1, rq2 = critic(flat, reference.reshape(1, -1))
                q_reference = torch.min(rq1, rq2)
                delta_eff = trainer._advantage_threshold(
                    (q1 - q2).abs(), config.advantage_hinge_delta,
                    config.hinge_twin_gap_weight, 0.0)
            econ_terms.append(
                -torch.relu(q_policy - q_reference - delta_eff).mean())
        else:
            econ_terms.append(-q_policy.mean())
        anchor_terms.append(anchor_deviation(quotes)
                            + trainer._gate_anchor(sampled["probs"]))
    econ = torch.stack(econ_terms).mean()
    anchor = lam * torch.stack(anchor_terms).mean()
    return out, econ, anchor


def _probe(env, states, lam, seed):
    """Measure the v8 anchor's gradient share and where the policy settles."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    trainer = DAGateTrainerV8(env, DAV8ExperimentConfig(anchor_weight=lam))
    n_agents = len(trainer.agent_names)

    econ_norms, anchor_norms = [], []
    for index in range(n_agents):
        out, econ, anchor = _joint_econ_and_anchor(trainer, states, index, lam)
        econ_norms.append(float(torch.autograd.grad(
            econ, out, retain_graph=True)[0].norm()))
        anchor_norms.append(float(torch.autograd.grad(
            anchor, out, retain_graph=True)[0].norm()))
    econ_magnitude = float(np.mean(econ_norms))
    anchor_magnitude = float(np.mean(anchor_norms))

    for _ in range(PROBE_STEPS):
        for index, name in enumerate(trainer.agent_names):
            _, econ, anchor = _joint_econ_and_anchor(trainer, states, index, lam)
            opt = trainer.actor_opts[name]
            opt.zero_grad()
            (econ + anchor).backward()
            opt.step()

    with torch.no_grad():
        anchor_values = np.array(
            [float(anchor_deviation(
                _policy_quotes(trainer, states, index, train=False)))
             for index in range(n_agents)])
        quote_rows = np.concatenate(
            [_policy_quotes(trainer, states, index, train=False).numpy()
             for index in range(n_agents)], axis=0)
        deviation = np.abs((quote_rows - TRUTH) / BOX)
        corner = float((deviation < CORNER_TOLERANCE).mean())
        price_deviation = float(
            (((quote_rows[:, [0, 2]] - TRUTH[[0, 2]]) / BOX[[0, 2]]) ** 2)
            .sum(axis=1).mean())
        quantity_deviation = float(
            (((quote_rows[:, [1, 3]] - TRUTH[[1, 3]]) / BOX[[1, 3]]) ** 2)
            .sum(axis=1).mean())

    return {
        "lambda": lam,
        "econ_grad_norm": econ_magnitude,
        "pen_grad_norm": anchor_magnitude,
        "grad_ratio": (anchor_magnitude / econ_magnitude
                       if econ_magnitude > 0 else float("inf")),
        "penalty_at_mid": float(lam * len(TRUTHFUL) * 0.5 ** 2),
        "mean_deviation_after_probe": float(anchor_values.mean()),
        "min_deviation_after_probe": float(anchor_values.min()),
        "max_deviation_after_probe": float(anchor_values.max()),
        "price_deviation_after_probe": price_deviation,
        "quantity_deviation_after_probe": quantity_deviation,
        "mean_quantity_mw": float(quote_rows[:, [1, 3]].mean()),
        "corner_fraction": corner,
        "action_spread": float(quote_rows.std(axis=0).mean()),
        "quote_min": float(quote_rows.min()),
        "quote_max": float(quote_rows.max()),
    }


def collapsed(row) -> bool:
    """A whole-fleet constant quote at the truthful corner is a collapse."""
    return row["action_spread"] <= 0.0 or row["corner_fraction"] >= 1.0


def calibrate(seed=123, grid=LAMBDA_GRID):
    """Probe every weight on the fixed v8 day and select one by the frozen rule."""
    env, states = _fixed_setup(seed)
    rows = [_probe(env, states, lam, seed) for lam in grid]
    doc = {
        "seed": seed,
        "trainer": "DAGateTrainerV8",
        "quote_map": "storage_quote_v8",
        "hinge_reference": list(REWARD_REFERENCE_QUOTE),
        "anchor_target": list(TRUTHFUL),
        "probe_steps": PROBE_STEPS,
        "corner_tolerance": CORNER_TOLERANCE,
        "econ_grad_norm_reference": float(
            np.mean([row["econ_grad_norm"] for row in rows])),
        "rows": rows,
    }
    selection = select_v7(doc)
    weight = selection["selected_lambda"]
    row = next(row for row in rows if row["lambda"] == weight)
    return dict(doc, selected_weight=weight,
                gradient_share=row["grad_ratio"], collapsed=collapsed(row),
                selection=selection)


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    # The probe's tensors are tiny; the default thread pool makes it an order
    # of magnitude slower without changing the measurement.
    torch.set_num_threads(1)
    doc = calibrate()
    print(json.dumps(doc, indent=1))
    if doc["selected_weight"] <= 0 or doc["collapsed"]:
        print("BLOCKED: the rule selected no non-collapsing positive weight",
              file=sys.stderr)
        sys.exit(1)
    out = Path("reports/v8/calibration/anchor_weight_v8.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "weight": doc["selected_weight"],
        "selected_by": "calibrate_dev_penalty_v8.select_v7",
        "gradient_share": doc["gradient_share"],
        "collapsed": doc["collapsed"],
        "rows": doc["rows"],
        "selection": doc["selection"],
    }, indent=2), encoding="utf-8")
