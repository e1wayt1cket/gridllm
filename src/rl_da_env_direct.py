"""The v8 window with the declared band as the executable action box.

The window, ledger, observation and block loop are the v8 ones. Two things
differ, both required by direct-payoff training:

* the action box is the rule's declared band (`storage_quote_direct_v8`), not
  the dense exploration box;
* the fixed-375 reference clear is not run. It exists only to feed the
  differential reward, so it is dead work here and its `REFERENCE_INFEASIBLE`
  failure aborts a day the policy itself cleared.

`step` mirrors `LocalDABiddingEnvV8.step` with the reference segment removed.
It is copied rather than parameterised because the two loops differ only by
that segment, so a parameter would be a flag nobody varies. The window clear,
price certification and `probe_block` are inherited unchanged.
"""

from __future__ import annotations

import numpy as np

from local_da_days_v8 import window_day_v8
from rl_da_env import (BLOCK_SIZE, E_MAX_MWH, GAP_TOLERANCE, N_BLOCKS,
                       PROBE_BLOCK, ROLL_HORIZON, SOC0, EpisodeClearingError,
                       block_payoffs, carried_soc, inventory_value)
from rl_da_env_v8 import LocalDABiddingEnvV8, clear_window_v8
from rl_env import PRICE_REF_CNY_MWH
from rl_spec_direct import ACTION_STORAGE_QUOTE_DIRECT


class LocalDABiddingEnvDirect(LocalDABiddingEnvV8):
    """`LocalDABiddingEnvV8` executing the declared band with no reference arm."""

    def __init__(self, *, seconds=120.0, roll_horizon=ROLL_HORIZON,
                 gap_tolerance=GAP_TOLERANCE):
        super().__init__(seconds=seconds, roll_horizon=roll_horizon,
                         gap_tolerance=gap_tolerance)
        self.action_spec = ACTION_STORAGE_QUOTE_DIRECT

    def step(self, actions):
        block = self.block_idx
        t_start = block * BLOCK_SIZE
        n_commit = min(BLOCK_SIZE, self.T - t_start)
        t_end = min(t_start + self.roll_horizon, self.T)

        quotes = {}
        self._prev_block_actions = {}
        for a in self.rl_agents:
            spec = self.spec_for(a)
            act = np.asarray(actions[a.name], dtype=float)
            if act.shape != (spec.dim,):
                raise ValueError(
                    f"{a.name} produced an action of shape {act.shape}, but "
                    f"its spec {spec.name!r} declares {spec.dim} components "
                    f"{spec.action_names}")
            quotes[a.name] = np.array(
                [np.clip(act[i], *spec.bounds[name])
                 for i, name in enumerate(spec.action_names)])
            self._prev_block_actions[a.name] = {
                name: np.full(self.T, quotes[a.name][i])
                for i, name in enumerate(spec.action_names)}
            for i, name in enumerate(spec.action_names):
                self.current_actions[a.name][name][t_start:t_end] = \
                    quotes[a.name][i]
        self._prev_block_index = block

        day = window_day_v8(self.pair, t_start, t_end, soc=self.prev_soc,
                            quotes=quotes)
        result = clear_window_v8(day, seconds=self.seconds,
                                 gap_tolerance=self.gap_tolerance)
        self._last_result = result
        if result["failure"] is not None:
            raise EpisodeClearingError(result["failure"],
                                       self.pair["load_date"], block)
        self._record_committed(day, result, n_commit)
        self.gap_solved_blocks += int(result["gap_solved"])
        self.price_retried_blocks += int(result["price_retried"])
        self.suboptimal_price_blocks += int(result["price_accepted_suboptimal"])

        if block == PROBE_BLOCK:
            self.probe_records.append(self.probe_block(block))

        pricing = result["pricing"]
        payoffs = block_payoffs(day, result["dispatch"],
                                pricing["lmp_cny_mwh"], n_commit)
        payoff = {nm: row["economic_payoff_cny"]
                  for nm, row in payoffs.items()}
        charge_mwh = {nm: row["charge_mwh"] for nm, row in payoffs.items()}
        discharge_mwh = {nm: row["discharge_mwh"] for nm, row in payoffs.items()}
        inventory = {nm: 0.0 for nm in payoffs}
        # Raw-LMP cash before the day-end valuation; the valuation is reported
        # separately so the counterfactual does not count it twice.
        raw_payoff = dict(payoff)
        if t_start + n_commit == self.T:
            inventory = inventory_value(day, result["dispatch"],
                                        e0_mwh=E_MAX_MWH * SOC0)
            for nm, value in inventory.items():
                payoff[nm] += value
        raw_soc = {a.name: float(result["dispatch"]["energy"][a.name][n_commit])
                   / E_MAX_MWH for a in self.rl_agents}
        for a in self.rl_agents:
            self.prev_soc[a.name] = carried_soc(
                result["dispatch"]["energy"][a.name][n_commit], a)

        buses = sorted(a.bus for a in self.rl_agents)
        mean_lmp = float(np.mean(pricing["lmp_cny_mwh"][:n_commit, buses]))
        for fc in self.forecasters.values():
            fc.update(mean_lmp)
        self._update_price_history(pricing, n_commit)

        self.block_idx += 1
        done = self.block_idx >= N_BLOCKS
        hist = np.array(list(self.hist_lmp)) if self.hist_lmp else None
        avg_lmp_hist = (float(np.mean(hist))
                        if hist is not None and hist.size else PRICE_REF_CNY_MWH)
        slr = self._compute_system_load_re_ratio(self.block_idx * BLOCK_SIZE)
        obs = {}
        for a in self.rl_agents:
            if done:
                obs[a.name] = np.zeros(self.obs_dim, dtype=np.float32)
                continue
            obs[a.name] = self._get_agent_obs(
                a, self.block_idx, hist, avg_lmp_hist, slr,
                *self._compute_opponent_features(a.name))

        settlement = None
        reward = payoff
        if t_start + n_commit == self.T:
            settlement = self._settlement_info(self._settle_committed_day())
            reward = {nm: settlement["per_block"][-1][nm]["economic_payoff_cny"]
                      for nm in self.agent_names}
        info = {"payoff": reward,
                "raw_payoff": raw_payoff,
                "raw_inventory": inventory,
                "payoff_basis": ("settlement_v1" if settlement
                                 else "raw_lmp_provisional"),
                "settlement": settlement,
                "soc_raw": raw_soc,
                "degradation_cny": {nm: row["degradation_cny"]
                                    for nm, row in payoffs.items()},
                "inventory_cny": inventory,
                "charge_mwh": charge_mwh,
                "discharge_mwh": discharge_mwh,
                "lmp": pricing["lmp_cny_mwh"][:n_commit],
                "price_status": result["price_status"],
                "price_accepted_suboptimal":
                    result["price_accepted_suboptimal"],
                "price_qualification": result.get("price_qualification"),
                "directions": result["directions"],
                "direction_unstable": result["direction_unstable"]}
        return obs, dict(reward), done, info
