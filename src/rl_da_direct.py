"""Direct MATD3 over the v8 quote box: the reward is the settled day payoff.

The v8 gate trainer learns from a differential reward hinged to a fixed-375
reference and held near truthful by an anchor. This trainer removes all three.
The reward is `env.block_settlement`: the day's V8 settlement ledger
decomposed by block, with the terminal stock valued once at the last block and
divided by the fixed scale. The day is priced once on its 96 concatenated
committed periods, because the secondary price limit is a property of the
series rather than of a 20-period window. The critic bootstraps the reward over
the 24-block day with `gamma = 1` and `done` at the last block, so
`scale * sum_t r_t` is exactly that day's settlement payoff.

The actor loss is the plain twin-critic minimum at the policy action, holding
the other agents' executed actions from the batch (CTDE). Replay stores the
environment's executed quote after its box projection, never the actor's raw
output, so the critic values the action the market actually cleared.

`DAV8DirectExperimentConfig.reward_mode` is `B`, which switches the parent's
C2 potential off; `anchor_weight` and `advantage_hinge_delta` are zero, which
switches the anchor and the hinge off in the inherited `update`.
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rl_b_c2_gate as base
from da_quote_map_v5 import QUOTE_DIM
from da_quote_map_v8 import (DENSE_BOX_HIGH, explore_legal_tail,
                             forward_policy_v8)
from rl_bidding import CentralizedCritic
from rl_da_env import BLOCK_SIZE, N_BLOCKS, EpisodeClearingError
from rl_da_gate_v7 import GateActorV5
from rl_da_gate_v8 import DAGateTrainerV8, DAV8ExperimentConfig
from rl_spec_direct import ACTION_STORAGE_QUOTE_DIRECT
from rl_spec_v7 import OBS_V7

# Per-update diagnostics the TensorBoard layer reads. The frozen v8 update
# returns only a summed critic loss, so the twin terms, the TD error and the
# pre-clipping gradient norms are observed by `_update_tap`.
UPDATE_DIAGNOSTIC_KEYS = (
    "actor_loss_by_agent",
    "critic1_loss_by_agent",
    "critic2_loss_by_agent",
    "q1_by_agent",
    "q2_by_agent",
    "td_error_by_agent",
    "critic_grad_norm_by_agent",
    "actor_grad_norm_by_agent",
)


@contextlib.contextmanager
def _update_tap():
    """Observe the frozen v8 update without changing what it computes.

    That update is pinned by the V8 manifest and returns only a summed critic
    loss. Replacing `mse_loss` for the duration of the call records each twin's
    term, and replacing `clip_grad_norm_` records the pre-clipping total norm of
    each backward. Both wrappers return the original result, so the update
    consumes the same values, backpropagates the same gradients and draws no
    extra randomness.

    Clipping is tapped rather than read off `.grad` afterwards because the
    actor loss backward flows through the critics and would otherwise be
    counted in their gradient.
    """
    losses, clips = [], []
    original_loss = torch.nn.functional.mse_loss
    original_clip = torch.nn.utils.clip_grad_norm_

    def recording_loss(prediction, target, *args, **kwargs):
        value = original_loss(prediction, target, *args, **kwargs)
        losses.append({
            "loss": float(value.detach()),
            "q_mean": float(prediction.detach().mean()),
            "td_error": float(
                (prediction.detach() - target.detach()).abs().mean()),
        })
        return value

    def recording_clip(parameters, max_norm, *args, **kwargs):
        total = original_clip(parameters, max_norm, *args, **kwargs)
        clips.append(float(total))
        return total

    torch.nn.functional.mse_loss = recording_loss
    torch.nn.utils.clip_grad_norm_ = recording_clip
    try:
        yield losses, clips
    finally:
        torch.nn.functional.mse_loss = original_loss
        torch.nn.utils.clip_grad_norm_ = original_clip


@contextlib.contextmanager
def _rand_on_device(device):
    """Allocate `torch.rand` results on `device` for the duration of a call.

    `da_quote_map_v8.forward_policy_v8` draws its Bernoulli gate sample with
    `torch.rand(...)` and no `device=`, so the draw lands on the CPU and the
    comparison against a CUDA probability raises. Every other operation in the
    map follows its input's device, so binding this one allocation is the whole
    device adaptation; the arithmetic is unchanged. Scoped to the map calls so
    nothing else in the process observes the binding.
    """
    original = torch.rand

    def rand(*args, **kwargs):
        kwargs.setdefault("device", device)
        return original(*args, **kwargs)

    torch.rand = rand
    try:
        yield
    finally:
        torch.rand = original


class _DeviceReplayBuffer(base.GateReplayBuffer):
    """The v8 replay buffer, handing each sampled batch back on `device`.

    The frozen v8 update samples and consumes a batch in one expression, so the
    batch is moved here rather than by rewriting that update. The buffer itself
    stays numpy; only the per-sample tensors change device.
    """

    def __init__(self, capacity: int, device: torch.device):
        super().__init__(capacity)
        self.device = torch.device(device)

    def sample(self, batch_size: int) -> dict:
        return {key: value.to(self.device)
                for key, value in super().sample(batch_size).items()}


@dataclass(frozen=True)
class DAV8DirectExperimentConfig(DAV8ExperimentConfig):
    """The v8 knobs with the differential reward and its regularisers removed.

    `gamma = 1` is the finite-horizon choice: the episode is one day, the
    terminal transition is `done`, and the reward is the day's own payoff, so a
    discounted target with `gamma < 1` would not equal what the day settled.
    The critic and exploration scales stay the v8 ones; the dense box is still
    what the actor's map resolves and what the anchor would normalise by.
    """

    experiment_id: str = "V8_direct_matd3_001"
    reward_mode: str = "B"
    reward_version: str = "settlement_v1"
    gamma: float = 1.0
    action_schema: str = "storage_quote_direct_v8"
    ALLOWED_ACTION_SCHEMAS: ClassVar[tuple] = ("storage_quote_direct_v8",)
    quote_map: str = "storage_quote_v8"
    anchor_weight: float = 0.0
    advantage_hinge_delta: float = 0.0
    # The v8 shape, with the first-version sizes the direct design asks for.
    # `start_steps` is unchanged: the pure-collection warmup is independent of
    # the reward.
    batch_size: int = 256
    buffer_capacity: int = 100_000
    target_policy_noise: float = 0.10
    target_noise_clip: float = 0.30
    # Four days of pure collection before the first gradient step. The v8
    # value (480 steps = 20 days) was sized for the hinge-pinned buffer; the
    # direct buffer fills from the same epsilon exploration, so the shorter
    # warmup only costs less data before learning starts.
    start_steps: int = 96
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4


class DirectMATD3Trainer(DAGateTrainerV8):
    """Twin-delayed MATD3 whose only actor signal is the settled payoff."""

    def __init__(self, env, experiment: DAV8DirectExperimentConfig,
                 *, agent_names: Optional[Sequence[str]] = None,
                 obs_spec=None, action_spec=None, device=None):
        # CPU unless the caller names a device. The default is not derived from
        # `torch.cuda.is_available()`, because a trainer's device is a property
        # of the run the caller asked for, not of the machine it happens to
        # find; the launcher chooses it and records it in `train.log`.
        self.device = torch.device("cpu" if device is None else device)
        if experiment.action_schema != ACTION_STORAGE_QUOTE_DIRECT.name:
            raise ValueError(
                "this trainer only builds "
                f"{ACTION_STORAGE_QUOTE_DIRECT.name}, got "
                f"{experiment.action_schema}")
        for label, given, required in (
                ("obs_spec", obs_spec, OBS_V7),
                ("action_spec", action_spec, ACTION_STORAGE_QUOTE_DIRECT)):
            if given is not None and given.name != required.name:
                raise ValueError(
                    f"this trainer only builds {label} {required.name}, "
                    f"got {given.name}")
        base.MATD3BC2Gate.__init__(
            self, env, experiment, agent_names=agent_names,
            obs_spec=obs_spec or OBS_V7,
            action_spec=action_spec or ACTION_STORAGE_QUOTE_DIRECT)
        self.obs_spec = OBS_V7
        self.action_spec = ACTION_STORAGE_QUOTE_DIRECT
        self.act_dim = QUOTE_DIM
        self.buffer = _DeviceReplayBuffer(self.experiment.buffer_capacity,
                                          self.device)
        self.actors = {nm: GateActorV5(self.obs_dim).to(self.device)
                       for nm in self.agent_names}
        self.actor_targets = {nm: GateActorV5(self.obs_dim).to(self.device)
                              for nm in self.agent_names}
        self.critics = {
            nm: CentralizedCritic(self.n_agents, self.obs_dim,
                                  self.act_dim).to(self.device)
            for nm in self.agent_names}
        self.critic_targets = {
            nm: CentralizedCritic(self.n_agents, self.obs_dim,
                                  self.act_dim).to(self.device)
            for nm in self.agent_names}
        for nm in self.agent_names:
            self.actor_targets[nm].load_state_dict(
                self.actors[nm].state_dict())
            self.critic_targets[nm].load_state_dict(
                self.critics[nm].state_dict())
            self.critic_targets[nm].eval()
        self.actor_opts = {
            nm: optim.Adam(self.actors[nm].parameters(),
                           lr=experiment.actor_lr, weight_decay=1e-5)
            for nm in self.agent_names}
        self.critic_opts = {
            nm: optim.Adam(self.critics[nm].parameters(),
                           lr=experiment.critic_lr, weight_decay=0.0)
            for nm in self.agent_names}
        self._current_episode = 0
        self._calibrating = False

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _policy_action(self, actor: nn.Module, obs: np.ndarray,
                       *, train: bool) -> dict:
        """The v8 action on the trainer device, with the pre-noise output.

        The v8 body is CPU-only in two ways: it indexes the actor with a CPU
        observation, and it converts every output with `.numpy()`, which a
        CUDA tensor refuses. The body is restated here rather than patched, so
        the exploration draws, the legal-tail branch and the diagnostic fields
        stay the v8 ones. `raw_*` is the actor's own output; the v8
        `price_logits` already carry the training noise.
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32,
                                device=self.device).unsqueeze(0)
        raw = actor(obs_t)
        policy_out = raw
        if train and self.experiment.price_noise_std > 0:
            noise = torch.randn_like(policy_out[..., 2:]) \
                * self.experiment.price_noise_std
            policy_out = torch.cat(
                [policy_out[..., :2], policy_out[..., 2:] + noise], dim=-1)
        gate_temp = self.current_gate_temperature() if train else 1.0
        with _rand_on_device(self.device):
            out = forward_policy_v8(policy_out, train=train,
                                    gate_temperature=gate_temp)
        quotes = out["quotes"].squeeze(0).detach().cpu().numpy().copy()
        gates = out["gates"].squeeze(0).detach().cpu().numpy()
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
        probs = out["probs"].squeeze(0).detach().cpu().numpy()
        gate_logits = out["gate_logits"].squeeze(0).detach().cpu().numpy()
        price_logits = out["quote_logits"].squeeze(0).detach().cpu().numpy()
        raw_gate_logits = raw[..., :2].squeeze(0).cpu().numpy().copy()
        raw_price_logits = raw[..., 2:].squeeze(0).cpu().numpy().copy()
        return {
            "quotes": quotes,
            "gates": gates,
            "probs": probs,
            "gate_logits": gate_logits,
            "price_logits": price_logits,
            "price_quotes": quotes.copy(),
            "sampled": gates.copy(),
            "mode": int(out["mode"].reshape(-1)[0].item()),
            "explored": explored,
            "exploration_source": source,
            "raw_gate_logits": raw_gate_logits,
            "raw_price_logits": raw_price_logits,
        }

    @staticmethod
    def _quote_diagnostic(diag: dict, executed, info: dict, name: str,
                          *, soc_before: float, soc_after: float) -> dict:
        """One block's quote path for one agent, as plain JSON numbers.

        `raw_*` is the actor's own output, `map_*` is what the quote map read
        (noise included in training), `quotes_mapped` is the map's output after
        the trainer's exploration override, and `quotes_executed` is what the
        market cleared after the environment's box projection. Keeping all four
        apart lets a collapsed action be traced to the actor, the map or the
        projection.
        """
        def floats(values):
            return [float(v) for v in np.asarray(values, dtype=float).reshape(-1)]

        executed = floats(executed)
        # A leg is on its boundary when the executed quote sits on either edge
        # of its declared box: price 0 or 1500, quantity 0 or 0.4.
        boundary = [
            bool(min(abs(value), abs(value - 1500.0)) <= 1e-6) if i in (0, 2)
            else bool(min(abs(value), abs(value - 0.4)) <= 1e-6)
            for i, value in enumerate(executed)]

        return {
            "soc_before": float(soc_before),
            "soc_after": float(soc_after),
            "gates": floats(diag["gates"]),
            "probs": floats(diag["probs"]),
            "raw_gate_logits": floats(diag["raw_gate_logits"]),
            "raw_price_logits": floats(diag["raw_price_logits"]),
            "map_gate_logits": floats(diag["gate_logits"]),
            "map_price_logits": floats(diag["price_logits"]),
            "quotes_mapped": floats(diag["quotes"]),
            "quotes_executed": executed,
            "boundary_hit": boundary,
            "explored": floats(diag["explored"]),
            "exploration_source": floats(diag["exploration_source"]),
            "charge_mwh": float(info["charge_mwh"][name]),
            "discharge_mwh": float(info["discharge_mwh"][name]),
            # The raw-LMP counterfactual for this block; the reward is the
            # day settlement's decomposition, recorded on the episode row.
            "payoff_cny": float(info["raw_payoff"][name]),
        }

    # ------------------------------------------------------------------
    # One training day
    # ------------------------------------------------------------------
    def train_day(self, env, pair: dict, *, blocks: int = N_BLOCKS) -> dict:
        """Clear one day's blocks and reward each agent with its own payoff.

        The environment's day settlement already carries the terminal-stock
        value on the last block, so the block sum times `fixed_scale` is the
        day's net settlement payoff; no second inventory term is added here.
        An aborted day raises before anything reaches the buffer, exactly as
        in the v8 trainer.
        """
        self._current_episode = self.episodes
        interval = int(self.experiment.calibration_interval)
        self._calibrating = bool(
            interval > 0 and (self.episodes + 1) % interval == 0)
        pair_id = f"{pair['load_date']}|{pair['price_date']}"
        self.episodes += 1
        self.exposure[pair_id] += 1
        obs = env.reset(pair)
        soc_path = {nm: [float(env.prev_soc[nm])] for nm in self.agent_names}
        payoff = {nm: [] for nm in self.agent_names}
        raw_payoff = {nm: [] for nm in self.agent_names}
        raw_inventory = {nm: 0.0 for nm in self.agent_names}
        charge_day = {nm: 0.0 for nm in self.agent_names}
        discharge_day = {nm: 0.0 for nm in self.agent_names}
        quote_sum = {nm: np.zeros(len(self.action_spec.action_names))
                     for nm in self.agent_names}
        losses = {"critic": [], "actor": []}
        update_aggs = {key: {nm: [] for nm in self.agent_names}
                       for key in UPDATE_DIAGNOSTIC_KEYS}
        pending = []
        diag_rows = []
        clearing_seconds = 0.0
        try:
            for t in range(blocks):
                soc_before = {nm: float(env.prev_soc[nm])
                              for nm in self.agent_names}
                actions, diags = self._fleet_action(obs, train=True)
                clearing_started = time.monotonic()
                next_obs, _, done, info = env.step(actions)
                clearing_seconds += time.monotonic() - clearing_started
                # The environment projects into the declared box; that
                # projection is the action the market cleared, so it is the
                # one replay keeps.
                executed = {
                    nm: np.asarray(
                        [env._prev_block_actions[nm][name][t * BLOCK_SIZE]
                         for name in self.action_spec.action_names], dtype=float)
                    for nm in self.agent_names}
                for nm in self.agent_names:
                    payoff[nm].append(float(info["payoff"][nm]))
                    raw_payoff[nm].append(float(info["raw_payoff"][nm]))
                    soc_path[nm].append(float(env.prev_soc[nm]))
                    charge_day[nm] += float(info["charge_mwh"][nm])
                    discharge_day[nm] += float(info["discharge_mwh"][nm])
                    quote_sum[nm] += np.asarray(
                        diags[nm]["price_quotes"], dtype=float)
                if info.get("raw_inventory"):
                    raw_inventory.update(info["raw_inventory"])
                diag_rows.append({
                    "block": t,
                    "agents": {
                        nm: self._quote_diagnostic(
                            diags[nm], executed[nm], info, nm,
                            soc_before=soc_before[nm],
                            soc_after=float(env.prev_soc[nm]))
                        for nm in self.agent_names}})
                pending.append((obs, executed, next_obs, done, diags))
                obs = next_obs
                if done:
                    break
        except EpisodeClearingError:
            # The cleared blocks still consumed solver work. Advancing the
            # counter keeps a round's checkpoint directory from colliding
            # with the previous round's when a day aborts mid-clear.
            self.total_steps += len(pending)
            raise
        if len(pending) != blocks:
            raise RuntimeError(f"{pair_id}: episode ended after "
                               f"{len(pending)} blocks")
        if env.block_settlement is None or len(env.block_settlement) != len(pending):
            raise RuntimeError(f"{pair_id}: the day settlement is missing or "
                               "does not cover every block")
        # The reward is the settlement ledger's per-block decomposition, not
        # the raw-LMP payoff the loop collected. Raw LMP stays diagnostic.
        payoff = {
            nm: [float(block[nm]["economic_payoff_cny"])
                 for block in env.block_settlement]
            for nm in self.agent_names}

        per_block = {nm: np.asarray(payoff[nm], dtype=float)
                     / self.experiment.fixed_scale
                     for nm in self.agent_names}

        anchor_terms = {nm: 0.0 for nm in self.agent_names}
        anchor_updates = 0
        for t, (obs_t, act_t, next_obs_t, done_t, diag_t) in enumerate(pending):
            options = self.agent_names
            reward = np.array([per_block[nm][t] for nm in options],
                              dtype=np.float32)
            extras = {
                "gates": np.stack([diag_t[nm]["gates"] for nm in options]),
                "probs": np.stack([diag_t[nm]["probs"] for nm in options]),
                "gate_logits": np.stack(
                    [diag_t[nm]["gate_logits"] for nm in options]),
                "price_logits": np.stack(
                    [diag_t[nm]["price_logits"] for nm in options]),
                "price_quotes": np.stack(
                    [diag_t[nm]["price_quotes"] for nm in options]),
                "sampled": np.stack(
                    [diag_t[nm]["sampled"] for nm in options]),
            }
            self.buffer.add(
                self._stack_obs(obs_t, options),
                np.stack([act_t[nm] for nm in options]),
                reward,
                self._stack_obs(next_obs_t, options),
                done_t, extras)
            self.total_steps += 1
            if len(self.buffer) >= self.experiment.batch_size \
                    and self.total_steps > self.experiment.start_steps:
                stats = self.update()
                for nm, value in (stats.get("anchor_by_agent") or {}).items():
                    if value is not None:
                        anchor_terms[nm] += float(value)
                if stats.get("critic_loss") is not None:
                    losses["critic"].append(float(stats["critic_loss"]))
                if stats.get("actor_loss") is not None:
                    losses["actor"].append(float(stats["actor_loss"]))
                for key in UPDATE_DIAGNOSTIC_KEYS:
                    for nm, value in (stats.get(key) or {}).items():
                        if value is not None:
                            update_aggs[key][nm].append(float(value))
                anchor_updates += 1
            self._accumulate_gate_stats(diag_t)
        mean = (lambda values: float(np.mean(values)) if values else None)
        settlement = env.day_settlement
        return {
            "pair_id": pair_id,
            "reward_version": "settlement_v1",
            "payoff_basis": "nodal_post",
            "per_block": {nm: list(per_block[nm]) for nm in self.agent_names},
            "settlement_cash_profit": {
                nm: float(settlement["units"][nm]["net_cash_cny"])
                for nm in self.agent_names},
            "terminal_inventory_value": {
                nm: float(settlement["units"][nm]["inventory_value_cny"])
                for nm in self.agent_names},
            "degradation_cost": {
                nm: float(settlement["units"][nm]["degradation_cny"])
                for nm in self.agent_names},
            "raw_lmp_counterfactual_profit": {
                nm: float(sum(raw_payoff[nm]) + raw_inventory[nm])
                for nm in self.agent_names},
            "trading_periods": {
                nm: int(env.day_activity[nm]["trading_periods"])
                for nm in self.agent_names},
            "charge_periods": {
                nm: int(env.day_activity[nm]["charge_periods"])
                for nm in self.agent_names},
            "discharge_periods": {
                nm: int(env.day_activity[nm]["discharge_periods"])
                for nm in self.agent_names},
            "soc_end": {nm: soc_path[nm][-1] for nm in self.agent_names},
            "charge_mwh": charge_day,
            "discharge_mwh": discharge_day,
            "mean_quotes": {nm: list(quote_sum[nm] / len(pending))
                            for nm in self.agent_names},
            "quote_diagnostics": diag_rows,
            "clearing_seconds": clearing_seconds,
            "critic_loss": mean(losses["critic"]),
            "actor_loss": mean(losses["actor"]),
            "update_diagnostics": {
                key: {nm: (mean(values) if values else None)
                      for nm, values in per.items()}
                for key, per in update_aggs.items()},
            "probe": [dict(record) for record in env.probe_records],
            "gate": self.gate_stats_snapshot(),
            "anchor_by_agent": {
                nm: (anchor_terms[nm] / anchor_updates
                     if anchor_updates else None)
                for nm in self.agent_names},
            "anchor_weight": float(self.experiment.anchor_weight),
        }

    # ------------------------------------------------------------------
    # Update diagnostics
    # ------------------------------------------------------------------
    def update(self) -> dict:
        """The frozen v8 update, plus the per-agent terms it does not return.

        The parent loops `agent_names` and calls the loss twice per agent, Q1
        then Q2; the tap records them in that order. The extra keys never feed
        back into an update, and the returned losses and counters are the
        parent's own.

        The batch arrives already on `self.device` from `_DeviceReplayBuffer`,
        and `_rand_on_device` binds the quote map's Bernoulli draw to it. The
        parent's own device-dependent branch -- `hinge_reference`, which builds
        a CPU reference quote -- is unreachable here because the direct config
        pins `advantage_hinge_delta` at 0; a nonzero value would raise on CUDA
        rather than silently train against a CPU tensor.
        """
        with _rand_on_device(self.device), _update_tap() as (calls, clips):
            stats = super().update()
        names = self.agent_names
        count = len(names)
        if stats.get("critic_loss") is not None and len(calls) == 2 * count:
            stats["critic1_loss_by_agent"] = {}
            stats["critic2_loss_by_agent"] = {}
            stats["q1_by_agent"] = {}
            stats["q2_by_agent"] = {}
            stats["td_error_by_agent"] = {}
            for i, nm in enumerate(names):
                q1, q2 = calls[2 * i], calls[2 * i + 1]
                stats["critic1_loss_by_agent"][nm] = q1["loss"]
                stats["critic2_loss_by_agent"][nm] = q2["loss"]
                stats["q1_by_agent"][nm] = q1["q_mean"]
                stats["q2_by_agent"][nm] = q2["q_mean"]
                stats["td_error_by_agent"][nm] = q1["td_error"]
            # One clip per agent in each loop: the critics first, then the
            # actors only when this is a policy-delay step.
            if len(clips) >= count:
                stats["critic_grad_norm_by_agent"] = {
                    nm: clips[i] for i, nm in enumerate(names)}
            if len(clips) == 2 * count:
                stats["actor_grad_norm_by_agent"] = {
                    nm: clips[count + i] for i, nm in enumerate(names)}
        return stats

    # ------------------------------------------------------------------
    # Checkpoint metadata
    # ------------------------------------------------------------------
    def save(self, root, **kwargs):
        """The v8 save, with the reward block describing the direct reward.

        `definition` stays `B`: it is the compatibility key `load` compares,
        and renaming it would refuse a resume. The direct marker is
        `b1_source`, which has no reference arm to name. The checkpoint schema
        is not revalidated because only string values change.
        """
        path = super().save(root, **kwargs)
        manifest_path = Path(root) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["reward"]["b1_source"] = "none; settled day payoff"
        manifest["reward"]["reward_version"] = "settlement_v1"
        manifest["reward"]["payoff_basis"] = "nodal_post"
        manifest["reward"]["settlement_scope"] = "96 concatenated committed periods"
        manifest["reward"].pop("reference_quote", None)
        manifest_path.write_text(json.dumps(manifest, indent=2),
                                 encoding="utf-8")
        return path
