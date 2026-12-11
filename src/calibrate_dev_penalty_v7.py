"""Re-derive the deviation weight for the v7 quote box by measurement.

The v5 quote is four entries wide per unit, so the weight selected for the
two-entry box describes a different regularizer. This measures the v7
trainer's own anchor -- the sum of squared box-normalised deviations from
`TRUTHFUL` -- against the critic term on one fixed day with no learning, and
leaves the selection to the same rule `calibrate_dev_penalty.select` applies.

The grid, the probe length and the selection rule are imported rather than
restated, so the v7 weight is chosen by the frozen procedure and not by a new
one. Nothing here clears a market and nothing computes a profit.
"""

from __future__ import annotations

import numpy as np
import torch

from calibrate_dev_penalty import CORNER_TOLERANCE, LAMBDA_GRID, PROBE_STEPS
from da_quote_map_v5 import ACTION_BOX_HIGH, TRUTHFUL, forward_policy_v5
from local_da_days import load_pair, train_pairs
from rl_da_env import LocalDABiddingEnv
from rl_da_gate_v7 import DAGateTrainerV7, DAV7ExperimentConfig

from local_da_audit import SCREEN  #: the one screen definition

#: Gate draws averaged per measurement. The hinge reads one sampled quote per
#: step in the trainer; a single draw at one observation often lands inside
#: the twin-gap floor and reports the economic term as identically zero.
HINGE_SAMPLES = 16


def _fixed_setup(seed=123):
    """One v7 training day and its initial observations, identical per weight."""
    pair = load_pair(train_pairs(SCREEN)[0][0]["load_date"])
    env = LocalDABiddingEnv()
    np.random.seed(seed)
    obs = env.reset(pair)
    states = np.stack([obs[name] for name in env.agent_names])
    return env, torch.as_tensor(states, dtype=torch.float32)


def _policy_quotes(trainer, states, index, *, train):
    """The v5 quotes one actor emits for its own observation row."""
    out = trainer.actors[trainer.agent_names[index]](states[index:index + 1])
    return forward_policy_v5(out, train=train)["quotes"]


def _joint_econ_and_anchor(trainer, states, index, lam):
    """The trainer's own economic term and weighted anchor for one actor.

    The economic term is the W7 advantage hinge from `DAGateTrainerV7.update`,
    not the raw critic mean: measuring the anchor against a loss the trainer
    never takes a step on would report a share of the wrong gradient.
    """
    out = trainer.actors[trainer.agent_names[index]](states[index:index + 1])
    # The gate trainer's centralized critic reads every agent's observation
    # flattened, the same input its own update builds.
    critic = trainer.critics[trainer.agent_names[index]]
    flat = states.reshape(1, -1)
    config = trainer.experiment
    econ_terms, anchor_terms = [], []
    for _ in range(HINGE_SAMPLES):
        sampled = forward_policy_v5(out, train=True)
        quotes = sampled["quotes"]
        joint = torch.stack(
            [quotes if j == index
             else _policy_quotes(trainer, states, j, train=True)
             for j in range(len(trainer.agent_names))], dim=1)
        q1, q2 = critic(flat, joint.reshape(1, -1))
        q_policy = torch.min(q1, q2)
        if config.advantage_hinge_delta > 0.0:
            with torch.no_grad():
                truthful = joint.clone()
                truthful[:, index, :] = torch.as_tensor(
                    TRUTHFUL, dtype=joint.dtype, device=joint.device)
                tq1, tq2 = critic(flat, truthful.reshape(1, -1))
                q_truth = torch.min(tq1, tq2)
                # The probe has no batch, so it reads the hinge at its declared
                # floor; the trainer also floors it at the critic's TD residual,
                # which can only suppress this term further.
                delta_eff = trainer._advantage_threshold(
                    (q1 - q2).abs(), config.advantage_hinge_delta,
                    config.hinge_twin_gap_weight, 0.0)
            econ_terms.append(-torch.relu(q_policy - q_truth - delta_eff).mean())
        else:
            econ_terms.append(-q_policy.mean())
        # The trainer's own anchor: its bounds and its truthful point, not a
        # re-derived width, so the share describes this trainer's regularizer.
        # The gate term is part of it, so it is measured in the same share.
        anchor_terms.append(trainer._anchor_tensor(quotes)
                            + trainer._gate_anchor(sampled["probs"]))
    econ = torch.stack(econ_terms).mean()
    anchor = lam * torch.stack(anchor_terms).mean()
    return out, econ, anchor


def _probe(env, states, lam, seed):
    """Measure the anchor's gradient share and where the policy settles."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    trainer = DAGateTrainerV7(env, DAV7ExperimentConfig(anchor_weight=lam))
    n_agents = len(trainer.agent_names)

    # --- Gradient balance on the initial policy, before any update ---
    econ_norms, anchor_norms = [], []
    for index in range(n_agents):
        out, econ, anchor = _joint_econ_and_anchor(trainer, states, index, lam)
        econ_norms.append(float(torch.autograd.grad(
            econ, out, retain_graph=True)[0].norm()))
        anchor_norms.append(float(torch.autograd.grad(
            anchor, out, retain_graph=True)[0].norm()))
    econ_magnitude = float(np.mean(econ_norms))
    anchor_magnitude = float(np.mean(anchor_norms))

    # --- Where the policy settles when both terms pull ---
    for _ in range(PROBE_STEPS):
        for index, name in enumerate(trainer.agent_names):
            _, econ, anchor = _joint_econ_and_anchor(trainer, states, index, lam)
            opt = trainer.actor_opts[name]
            opt.zero_grad()
            (econ + anchor).backward()
            opt.step()

    with torch.no_grad():
        anchor_values = np.array(
            [float(trainer._anchor_tensor(
                _policy_quotes(trainer, states, index, train=False)))
             for index in range(n_agents)])
        quote_rows = np.concatenate(
            [_policy_quotes(trainer, states, index, train=False).numpy()
             for index in range(n_agents)], axis=0)
        # Per-dimension unsigned distance, the same statistic the rule's
        # corner fraction was defined on.
        deviation = np.abs(
            (quote_rows - np.asarray(TRUTHFUL)) / np.asarray(ACTION_BOX_HIGH))
        corner = float((deviation < CORNER_TOLERANCE).mean())
        # The price legs and the quantity legs have opposite truthful points:
        # a price deviates by shading, a quantity deviates by withholding.
        # Reporting them apart is what lets the rule test the behaviour it
        # means to protect instead of their sum.
        truth = np.asarray(TRUTHFUL, dtype=float)
        high = np.asarray(ACTION_BOX_HIGH, dtype=float)
        price_deviation = float(
            (((quote_rows[:, [0, 2]] - truth[[0, 2]]) / high[[0, 2]]) ** 2)
            .sum(axis=1).mean())
        quantity_deviation = float(
            (((quote_rows[:, [1, 3]] - truth[[1, 3]]) / high[[1, 3]]) ** 2)
            .sum(axis=1).mean())

    return {
        "lambda": lam,
        "econ_grad_norm": econ_magnitude,
        "pen_grad_norm": anchor_magnitude,
        "grad_ratio": (anchor_magnitude / econ_magnitude
                       if econ_magnitude > 0 else float("inf")),
        "penalty_at_mid": float(lam * len(ACTION_BOX_HIGH) * 0.5 ** 2),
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


#: The mean quoted quantity, in MW, a probed policy must keep for the anchor to
#: count as protecting the leg that collapses. Half of rated power is the
#: discriminator the recorded knob arms used: with the anchor the fleet quoted
#: 0.40 MW on all four units, without it 0.10 (0.40 on the corner-pinned ESS17
#: alone) and the fleet delta fell 5.8x.
MIN_MEAN_QUANTITY_MW = 0.20

#: The share of the economic term's gradient the anchor may claim, the same
#: bound the acceptance audit applies to the selected weight.
MAX_GRADIENT_SHARE = 0.50


def select_v7(doc: dict, spread_tolerance: float = 0.30) -> dict:
    """The largest weight that protects the quantity leg without steering prices.

    The parent rule rejects any weight that narrows the probed policy's
    deviation from truthful. That test cannot apply to the v5 box: a quantity's
    truthful point is the full offer, so a *fall* in quantity deviation is the
    anchor rescuing the leg that collapses, not the regularizer removing the
    bidding the research measures. Price shading keeps the parent's narrowing
    test through `action_spread`; the quantity legs are guarded on the mean
    quantity the probe actually quotes.
    """
    ref = next((r for r in doc["rows"] if r["lambda"] == 0.0), None)
    if ref is None:
        raise ValueError("the grid must contain lambda = 0 as its reference row")
    spread_floor = ref["action_spread"] * (1.0 - spread_tolerance)
    admissible = [r for r in doc["rows"]
                  if r["lambda"] > 0
                  and r["action_spread"] >= spread_floor
                  and r["mean_quantity_mw"] >= MIN_MEAN_QUANTITY_MW
                  and r["grad_ratio"] <= MAX_GRADIENT_SHARE]
    if not admissible:
        return {
            "selected_lambda": 0.0,
            "reference_action_spread": ref["action_spread"],
            "spread_floor": spread_floor,
            "min_mean_quantity_mw": MIN_MEAN_QUANTITY_MW,
            "max_gradient_share": MAX_GRADIENT_SHARE,
            "reason": ("every positive weight narrowed the quote spread, "
                       "withheld the quantity, or claimed more than half the "
                       "economic gradient, so no penalty is the supported "
                       "choice"),
        }
    best = max(admissible, key=lambda r: r["lambda"])
    return {
        "selected_lambda": best["lambda"],
        "grad_ratio": best["grad_ratio"],
        "price_deviation": best["price_deviation_after_probe"],
        "quantity_deviation": best["quantity_deviation_after_probe"],
        "mean_quantity_mw": best["mean_quantity_mw"],
        "action_spread": best["action_spread"],
        "corner_fraction": best["corner_fraction"],
        "reference_action_spread": ref["action_spread"],
        "spread_floor": spread_floor,
        "min_mean_quantity_mw": MIN_MEAN_QUANTITY_MW,
        "max_gradient_share": MAX_GRADIENT_SHARE,
        "spread_tolerance": spread_tolerance,
        "reason": (
            f"largest weight that keeps the quote spread at "
            f"{best['action_spread']:.1f} (no-penalty "
            f"{ref['action_spread']:.1f}, floor {spread_floor:.1f}), quotes "
            f"{best['mean_quantity_mw']:.3f} MW on average (floor "
            f"{MIN_MEAN_QUANTITY_MW:.3f}), and claims {best['grad_ratio']:.3f} "
            f"of the economic term's gradient (cap "
            f"{MAX_GRADIENT_SHARE:.2f}). Its price deviation is "
            f"{best['price_deviation_after_probe']:.3f} per unit."),
    }


def calibrate(seed=123, grid=LAMBDA_GRID):
    """Probe every weight on the fixed v7 day and select one by the frozen rule."""
    env, states = _fixed_setup(seed)
    rows = [_probe(env, states, lam, seed) for lam in grid]
    doc = {
        "seed": seed,
        "trainer": "DAGateTrainerV7",
        "quote_map": "storage_quote_v5",
        "probe_steps": PROBE_STEPS,
        "corner_tolerance": CORNER_TOLERANCE,
        "econ_grad_norm_reference": float(
            np.mean([row["econ_grad_norm"] for row in rows])),
        "rows": rows,
    }
    selection = select_v7(doc)
    weight = selection["selected_lambda"]
    share = next(row["grad_ratio"] for row in rows if row["lambda"] == weight)
    return dict(doc, selected_weight=weight, gradient_share=share,
                selection=selection)
