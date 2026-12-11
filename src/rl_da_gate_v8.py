"""Twin-delayed MATD3 over the v8 dense quote box, referenced to fixed 375.

Three objects stay separate here, as D4 requires:

* the **anchor** pulls the policy toward the truthful declaration
  (`da_quote_map_v8.anchor_deviation`, dense-box normalised);
* the **reward reference** is the fixed `[0.0, 0.4, 375.0, 0.4]` arm, valued
  by the critic only in the actor's advantage hinge;
* the **normaliser** is the dense box `(150, 0.4, 900, 0.4)`.

The hinge is the v7 construction with the reference quote changed from truthful
to 375: only the anchored agent's quote is replaced, every other agent keeps
the batch's action. This is a critic valuation, not a cleared counterfactual;
the reported KPI is `counterfactual_eval`'s paired day clear.

The parent's `train_day`, `load`, gate anchor and advantage floor are reused.
`update` and `save` are copied because the parent hard-codes the v5 box's
highs and the truthful arm's name in its written metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rl_b_c2_gate as base
from c2_reward import C2Config
from checkpoint_loader_v2 import load_checkpoint
from checkpoint_writer_v2 import save_checkpoint
from da_quote_map import fleet_mode
from da_quote_map_v5 import POLICY_DIM, QUOTE_DIM
from da_quote_map_v8 import (DENSE_BOX_HIGH, TRUTHFUL, anchor_deviation,
                             explore_legal_tail, forward_policy_v8,
                             target_quotes_v8)
from rl_bidding import CentralizedCritic
from rl_da_gate_v7 import DAV7ExperimentConfig, GateActorV5
from rl_spec_v7 import OBS_V7
from rl_spec_v8 import ACTION_STORAGE_QUOTE_V8, REWARD_REFERENCE_QUOTE


def hinge_reference(actions: torch.Tensor, agent: int,
                    quote=REWARD_REFERENCE_QUOTE) -> torch.Tensor:
    """The reference arm: only `agent`'s quote changes, `a_{-i}` stays as given.

    Detached, so no gradient flows through the reference valuation; the state
    too is the batch's own, which is why this is one agent's counterfactual and
    not a different day.
    """
    reference = actions.detach().clone()
    reference[:, agent, :] = torch.as_tensor(quote, dtype=actions.dtype)
    return reference


@dataclass(frozen=True)
class DAV8ExperimentConfig(DAV7ExperimentConfig):
    """The parent's knobs over the v8 quote box and its fixed-375 reference."""

    experiment_id: str = "MATD3_DA_GATE_v8"
    action_schema: str = "storage_quote_v8"
    ALLOWED_ACTION_SCHEMAS: ClassVar[tuple] = ("storage_quote_v8",)
    quote_map: str = "storage_quote_v8"
    # Re-derived by `calibrate_dev_penalty_v8` against the 375 reference; the
    # v7 value is not inherited because the dense box divides the discharge
    # deviation by 900 instead of 300. This is the record's selected weight,
    # and a test refuses a drift from it.
    anchor_weight: float = 0.05


class DAGateTrainerV8(base.MATD3BC2Gate):
    """Twin-delayed MATD3 over the four-entry v8 storage quote."""

    def __init__(self, env, experiment: DAV8ExperimentConfig,
                 *, agent_names: Optional[Sequence[str]] = None,
                 obs_spec=None, action_spec=None):
        if experiment.action_schema != ACTION_STORAGE_QUOTE_V8.name:
            raise ValueError(
                "this trainer only builds "
                f"{ACTION_STORAGE_QUOTE_V8.name}, got "
                f"{experiment.action_schema}")
        for label, given, required in (
                ("obs_spec", obs_spec, OBS_V7),
                ("action_spec", action_spec, ACTION_STORAGE_QUOTE_V8)):
            if given is not None and given.name != required.name:
                raise ValueError(
                    f"this trainer only builds {label} {required.name}, "
                    f"got {given.name}")
        super().__init__(env, experiment, agent_names=agent_names,
                         obs_spec=obs_spec or OBS_V7,
                         action_spec=action_spec or ACTION_STORAGE_QUOTE_V8)
        self.obs_spec = OBS_V7
        self.action_spec = ACTION_STORAGE_QUOTE_V8
        self.act_dim = QUOTE_DIM
        self.actors = {nm: GateActorV5(self.obs_dim)
                       for nm in self.agent_names}
        self.actor_targets = {nm: GateActorV5(self.obs_dim)
                              for nm in self.agent_names}
        self.critics = {
            nm: CentralizedCritic(self.n_agents, self.obs_dim, self.act_dim)
            for nm in self.agent_names}
        self.critic_targets = {
            nm: CentralizedCritic(self.n_agents, self.obs_dim, self.act_dim)
            for nm in self.agent_names}
        for nm in self.agent_names:
            self.actor_targets[nm].load_state_dict(
                self.actors[nm].state_dict())
            self.critic_targets[nm].load_state_dict(
                self.critics[nm].state_dict())
            self.critic_targets[nm].eval()
        self.actor_opts = {
            nm: optim.Adam(self.actors[nm].parameters(), lr=experiment.lr,
                           weight_decay=1e-5)
            for nm in self.agent_names}
        self.critic_opts = {
            nm: optim.Adam(self.critics[nm].parameters(), lr=experiment.lr,
                           weight_decay=0.0)
            for nm in self.agent_names}
        self._current_episode = 0
        self._calibrating = False

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def current_gate_temperature(self) -> float:
        return self.experiment.gate_temperature_at(self._current_episode)

    def _policy_action(self, actor: nn.Module, obs: np.ndarray,
                       *, train: bool) -> dict:
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        policy_out = actor(obs_t)
        if train and self.experiment.price_noise_std > 0:
            noise = torch.randn_like(policy_out[..., 2:]) \
                * self.experiment.price_noise_std
            policy_out = torch.cat(
                [policy_out[..., :2], policy_out[..., 2:] + noise], dim=-1)
        gate_temp = self.current_gate_temperature() if train else 1.0
        out = forward_policy_v8(policy_out, train=train,
                                gate_temperature=gate_temp)
        quotes = out["quotes"].squeeze(0).detach().numpy().copy()
        gates = out["gates"].squeeze(0).detach().numpy()
        explored = np.zeros(2, dtype=np.float32)
        source = np.zeros(2, dtype=np.float32)
        if train:
            eps = self.experiment.exploration_epsilon_at(
                self._current_episode)
            for leg in (1, 0):
                p = eps if leg == 1 else eps * \
                    self.experiment.exploration_charge_scale
                if p > 0.0 and np.random.rand() < p and gates[leg] > 0.0:
                    price_high = DENSE_BOX_HIGH[2 * leg]
                    quantity_high = DENSE_BOX_HIGH[2 * leg + 1]
                    if np.random.rand() < \
                            self.experiment.exploration_high_fraction:
                        quotes[2 * leg] = price_high * (
                            0.8 + 0.2 * np.random.rand())
                        quotes[2 * leg + 1] = quantity_high * (
                            0.8 + 0.2 * np.random.rand())
                        source[leg] = 2.0
                    else:
                        quotes[2 * leg] = price_high * np.random.rand()
                        quotes[2 * leg + 1] = quantity_high * np.random.rand()
                        source[leg] = 1.0
                    explored[leg] = 1.0
            if self._calibrating:
                for leg in (1, 0):
                    if gates[leg] > 0.0:
                        quotes[2 * leg] = \
                            DENSE_BOX_HIGH[2 * leg] * np.random.rand()
                        quotes[2 * leg + 1] = \
                            DENSE_BOX_HIGH[2 * leg + 1] * np.random.rand()
                        explored[leg] = 1.0
                        source[leg] = 3.0
            # The legal-tail branch is a separate draw over (dense, 1500]; it
            # shares the exploration epsilon rather than adding a new knob.
            tail = explore_legal_tail(quotes, gates, np.random, eps)
            if not np.array_equal(tail, quotes):
                for leg in (0, 1):
                    if not np.array_equal(tail[2 * leg:2 * leg + 2],
                                          quotes[2 * leg:2 * leg + 2]):
                        explored[leg] = 1.0
                        source[leg] = 4.0
                quotes = np.asarray(tail, dtype=float)
        return {
            "quotes": quotes,
            "gates": gates,
            "probs": out["probs"].squeeze(0).detach().numpy(),
            "gate_logits": out["gate_logits"].squeeze(0).detach().numpy(),
            "price_logits": out["quote_logits"].squeeze(0).detach().numpy(),
            "price_quotes": quotes.copy(),
            "sampled": gates.copy(),
            "mode": int(out["mode"].reshape(-1)[0].item()),
            "explored": explored,
            "exploration_source": source,
        }

    def _target_quotes(self, actor: nn.Module,
                       next_obs: torch.Tensor) -> torch.Tensor:
        policy_out = actor(next_obs)
        noise = (torch.randn_like(policy_out[..., 2:])
                 * self.experiment.target_policy_noise).clamp(
                     -self.experiment.target_noise_clip,
                     self.experiment.target_noise_clip)
        policy_out = torch.cat(
            [policy_out[..., :2], policy_out[..., 2:] + noise], dim=-1)
        return target_quotes_v8(policy_out)

    def _actor_loss_quotes(self, policy_out: torch.Tensor) -> torch.Tensor:
        return forward_policy_v8(
            policy_out, train=True,
            gate_temperature=self.current_gate_temperature())["quotes"]

    def _anchor_tensor(self, quotes: torch.Tensor) -> torch.Tensor:
        """Dense-box distance from the truthful declaration, not from 375."""
        return anchor_deviation(quotes)

    @staticmethod
    def _gate_anchor(probs: torch.Tensor) -> torch.Tensor:
        return probs.pow(2).sum(dim=-1).mean()

    @staticmethod
    def _advantage_threshold(twin_gap: torch.Tensor, hinge_delta: float,
                             twin_weight: float,
                             residual: float) -> torch.Tensor:
        return torch.clamp(float(twin_weight) * twin_gap,
                           min=max(float(hinge_delta), float(residual)))

    def _accumulate_gate_stats(self, diags) -> None:
        highs = np.asarray(DENSE_BOX_HIGH, dtype=float)
        modes = []
        for nm in self.agent_names:
            d = diags[nm]
            modes.append(d["mode"])
            gates = np.asarray(d["gates"], dtype=float) > 0.0
            for leg_idx, leg in enumerate(("charge", "discharge")):
                self.gate_stats["open"][(nm, leg)] += int(gates[leg_idx])
                self.gate_stats["prob_sum"][(nm, leg)] += float(
                    d["probs"][leg_idx])
            executed = np.asarray(d["quotes"], dtype=float)
            open_idx = np.array(
                [2 * leg + k for leg in np.flatnonzero(gates) for k in (0, 1)],
                dtype=int)
            if open_idx.size:
                open_quotes = executed[open_idx]
                open_highs = highs[open_idx]
                self.gate_stats["saturated_upper"] += int(
                    np.sum(open_quotes >= 0.99 * open_highs))
                self.gate_stats["saturated_lower"] += int(
                    np.sum(open_quotes <= 0.01 * open_highs))
        self.gate_stats["modes"][fleet_mode(modes)] += 1
        self.gate_stats["steps"] += 1

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    def update(self) -> dict:
        """The v7 update with the hinge referenced to fixed 375, not truthful.

        Everything else -- the critic losses, the twin-gap floor, the anchor
        term and its gate component -- is the v7 construction.
        """
        if len(self.buffer) < self.experiment.batch_size:
            return {"critic_loss": None, "actor_loss": None,
                    "q1_mean": None, "q2_mean": None, "q_gap": None,
                    "reward_scale": self.experiment.fixed_scale}
        batch = self.buffer.sample(self.experiment.batch_size)
        obs = batch["obs"]
        act = batch["actions"]
        rew = batch["rewards"]
        next_obs = batch["next_obs"]
        done = batch["done"]
        batch_size = obs.shape[0]
        obs_flat = obs.reshape(batch_size, -1)
        critic_losses, q1s, q2s, q_gaps, residuals = [], [], [], [], []

        for i, nm in enumerate(self.agent_names):
            critic = self.critics[nm]
            target_critic = self.critic_targets[nm]
            with torch.no_grad():
                target_actions = torch.stack(
                    [self._target_quotes(self.actor_targets[nm2],
                                         next_obs[:, j, :])
                     for j, nm2 in enumerate(self.agent_names)], dim=1)
                target_q1, target_q2 = target_critic(
                    obs_flat, target_actions.reshape(batch_size, -1))
                target = rew[:, i:i + 1] + self.experiment.gamma \
                    * (1.0 - done[:, None]) * torch.min(target_q1, target_q2)
            current_q1, current_q2 = critic(obs_flat, act.reshape(
                batch_size, -1))
            loss = nn.functional.mse_loss(current_q1, target) \
                + nn.functional.mse_loss(current_q2, target)
            self.critic_opts[nm].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            self.critic_opts[nm].step()
            critic_losses.append(float(loss.detach()))
            q1s.append(float(current_q1.mean().detach()))
            q2s.append(float(current_q2.mean().detach()))
            q_gaps.append(float((current_q1 - current_q2).abs().mean()
                                .detach()))
            residuals.append(float((torch.minimum(current_q1, current_q2)
                                    - target).abs().mean().detach()))

        actor_losses = {}
        anchor_logs = {}
        hinge_adv_logs = {}
        hinge_active_logs = {}
        hinge_twin_logs = {}
        anchor_weight = float(self.experiment.anchor_weight)
        hinge_delta = float(self.experiment.advantage_hinge_delta)
        twin_weight = float(self.experiment.hinge_twin_gap_weight)
        if self.total_steps % max(self.experiment.policy_delay, 1) == 0:
            for i, nm in enumerate(self.agent_names):
                actor = self.actors[nm]
                critic = self.critics[nm]
                policy_out = actor(obs[:, i, :])
                quotes_i = self._actor_loss_quotes(policy_out)
                gate_probs = forward_policy_v8(
                    policy_out, train=True,
                    gate_temperature=self.current_gate_temperature())["probs"]
                replaced = act.clone()
                replaced[:, i, :] = quotes_i
                q1, q2 = critic(obs_flat, replaced.reshape(batch_size, -1))
                q_policy = torch.min(q1, q2)
                if hinge_delta > 0.0:
                    # The reference arm replaces only this agent's quote; the
                    # other agents keep the batch's action, so the difference
                    # is the anchored agent's alone.
                    with torch.no_grad():
                        reference = hinge_reference(act, i)
                        rq1, rq2 = critic(
                            obs_flat, reference.reshape(batch_size, -1))
                        q_reference = torch.min(rq1, rq2)
                        twin_gap = (q1 - q2).abs()
                        delta_eff = self._advantage_threshold(
                            twin_gap, hinge_delta, twin_weight, residuals[i])
                    advantage = q_policy - q_reference
                    loss = -nn.functional.relu(
                        advantage - delta_eff).mean()
                    hinge_adv_logs[nm] = float(advantage.mean().detach())
                    hinge_active_logs[nm] = float(
                        (advantage > delta_eff).float().mean().detach())
                    hinge_twin_logs[nm] = float(twin_gap.mean().detach())
                else:
                    loss = -q_policy.mean()
                if anchor_weight > 0.0:
                    anchor = (self._anchor_tensor(quotes_i)
                              + self._gate_anchor(gate_probs))
                    loss = loss + anchor_weight * anchor
                    anchor_logs[nm] = float(anchor.detach())
                self.actor_opts[nm].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                self.actor_opts[nm].step()
                actor_losses[nm] = float(loss.detach())

        for nm in self.agent_names:
            for target, source in (
                    (self.actor_targets[nm], self.actors[nm]),
                    (self.critic_targets[nm], self.critics[nm])):
                for tp, sp in zip(target.parameters(), source.parameters()):
                    tp.data.copy_(self.experiment.tau * sp.data
                                  + (1.0 - self.experiment.tau) * tp.data)
        self.updates += 1
        losses = [float(np.mean(critic_losses))] \
            + [float(v) for v in actor_losses.values()]
        if not np.all(np.isfinite(losses)):
            raise FloatingPointError(
                f"update {self.updates}: non-finite loss "
                f"{[v for v in losses if not np.isfinite(v)]}")
        return {
            "critic_loss": float(np.mean(critic_losses)),
            "actor_loss": (float(np.mean(list(actor_losses.values())))
                           if actor_losses else None),
            "actor_loss_by_agent": actor_losses,
            "anchor_by_agent": anchor_logs,
            "anchor_weight": anchor_weight,
            "hinge_advantage_by_agent": hinge_adv_logs,
            "hinge_active_fraction_by_agent": hinge_active_logs,
            "hinge_twin_gap_by_agent": hinge_twin_logs,
            "hinge_delta": hinge_delta,
            "q1_mean": float(np.mean(q1s)),
            "q2_mean": float(np.mean(q2s)),
            "q_gap": float(np.mean(q_gaps)),
            "reward_scale": self.experiment.fixed_scale,
        }

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------
    def save(self, root, *, level: str, dataset: str, seed: int,
             config_hash_value: str, data: Optional[dict] = None,
             code_revision: str = "working-tree",
             exposure_log: Optional[str] = None,
             eval_provenance: Optional[str] = None):
        if level == "bundle" and not data:
            raise ValueError("a bundle checkpoint needs the four data hashes")
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        exposure_path = root / "exposure.json"
        exposure_path.write_text(
            json.dumps(dict(sorted(self.exposure.items())), indent=2),
            encoding="utf-8")
        exposure_log = exposure_log or str(exposure_path)
        reward = {
            "definition": self.experiment.reward_mode,
            "gamma": self.experiment.gamma,
            "scale": self.experiment.fixed_scale,
            "potential": (C2Config(gamma=self.experiment.gamma).__dict__
                          if self.experiment.uses_c2 else None),
            "normalization": "fixed_scale_only",
            "terminal_rule": "terminal_soc_free_inventory_at_last_external_price",
            # The stored arm posts the fixed reference on every unit; it is a
            # state-only offset, not the per-agent hinge counterfactual.
            "b1_source": "local_da_env_v8_fixed_375_window",
            "reference_quote": list(REWARD_REFERENCE_QUOTE),
            "gate": {
                "policy_dim": POLICY_DIM,
                "quote_dim": QUOTE_DIM,
                "leg_highs": list(DENSE_BOX_HIGH),
                "temperature": 1.0,
                "estimator": "straight_through_bernoulli",
                "initial_probability": 0.5,
                "temperature_schedule": {
                    "start": self.experiment.gate_temperature_start,
                    "end": self.experiment.gate_temperature_end,
                    "warmup_episodes": self.experiment.gate_warmup_episodes,
                },
            },
            "price_noise_std": self.experiment.price_noise_std,
        }
        counters = {
            "total_steps": self.total_steps,
            "episode": self.episodes,
            "updates": self.updates,
            "buffer_len": len(self.buffer),
        }
        optimizers = {}
        for nm in self.agent_names:
            optimizers[f"actor_{nm}"] = self.actor_opts[nm]
            optimizers[f"critic_{nm}"] = self.critic_opts[nm]
        return save_checkpoint(
            root, level=level, run_id=self.experiment.experiment_id,
            dataset=dataset, seed=seed, code_revision=code_revision,
            config_hash=config_hash_value,
            specs={
                "obs_spec": {"name": self.obs_spec.name,
                             "version": self.obs_spec.version},
                "action_spec": {"name": self.action_spec.name,
                                "version": self.action_spec.version},
            },
            actors=self.actors, actor_targets=self.actor_targets,
            critics=self.critics, critic_targets=self.critic_targets,
            optimizers=optimizers, counters=counters, reward=reward,
            data=data or {},
            hyperparameters=self.experiment.as_dict(),
            exposure_log=exposure_log, eval_provenance=eval_provenance,
            buffer=self.buffer)

    def load(self, root) -> dict:
        bundle = load_checkpoint(root)
        specs = bundle["manifest"].get("specs", {})
        action = specs.get("action_spec", {}).get("name")
        obs = specs.get("obs_spec", {}).get("name")
        if action != self.action_spec.name or obs != self.obs_spec.name:
            raise ValueError(
                f"checkpoint specs obs {obs!r} / action {action!r} are not "
                f"{self.obs_spec.name!r} / {self.action_spec.name!r}; the "
                "v8 quote box cannot reuse an earlier one")
        return base.MATD3BC2Gate.load(self, root)
