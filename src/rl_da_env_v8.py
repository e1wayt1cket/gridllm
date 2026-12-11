"""Clear one training block at a time on the v8 window and quote box.

Same market, ledger and observation as the v7 environment; three things differ:

* the window carries the rule's `0-1500` bid band (`local_da_days_v8`);
* the action is `storage_quote_v8`, the dense box `(150, 0.4, 900, 0.4)`;
* the differential reward's baseline arm posts the fixed reference
  `[0.0, 0.4, 375.0, 0.4]` on every unit, not the truthful vector.

The stored baseline is a **state-only offset**: it is a function of the state
and the other agents' bids, so it cancels in the within-sample advantage over
one agent's action. The per-agent counterfactual lives in the actor's hinge
(`rl_da_gate_v8`), which replaces only the anchored agent's quote and lets the
critic value it. The reported KPI is neither: it is the paired day clear of
`counterfactual_eval`.

A pricing solve that returns `SUBOPTIMAL` but reproduces the award's objective
inside the same tolerance the frozen gate already applies may price the award;
the solver status is recorded and never reported as `OPTIMAL`. A solve whose
objective differs, or that returns no price vector, still fails.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from local_da_accounting import ac_replay, physical_audit
from local_da_clearing import ClearingModel
from local_da_days_v8 import window_day_v8
from local_da_price_certification import (PASSING, certify_day,
                                          certify_prices)
from local_da_settlement_v8 import settle_blocks_v8
from rl_da_env import (BLOCK_SIZE, E_MAX_MWH, GAP_TOLERANCE, N_BLOCKS,
                       PROBE_BLOCK, ROLL_HORIZON, SOC0, EpisodeClearingError,
                       block_payoffs, carried_soc, clear_window,
                       directions_consistent, inventory_value, storage_agents)
from rl_env import PRICE_REF_CNY_MWH, BiddingEnv
from rl_spec_v7 import OBS_V7
from rl_spec_v8 import ACTION_STORAGE_QUOTE_V8, REWARD_REFERENCE_QUOTE

REFERENCE_FAILURE = "REFERENCE_INFEASIBLE"


def price_acceptance(dispatch, pricing, *, gap_solved, gap_tolerance) -> dict:
    """Whether a pricing solve the frozen gate refused may still price the award.

    The frozen gate fails on `pricing["optimal"]` before comparing objectives,
    so a `SUBOPTIMAL` barrier solve with a valid price vector never reaches the
    comparison. This repeats the same tolerance the frozen code applies and
    accepts only when the objective difference is inside it.

    A pricing solve that is not certified is not the certified optimum; the
    caller records `solver_status` and must not report it as `OPTIMAL`.
    """
    if pricing is None or "lmp_cny_mwh" not in pricing:
        return {"accept": False, "reason": "NO_PRICE_VECTOR",
                "solver_status": None, "objective_delta": None,
                "tolerance": None}
    if int(pricing.get("solution_count", 0)) <= 0:
        return {"accept": False, "reason": "NO_SOLUTION",
                "solver_status": int(pricing.get("solver_status", -1)),
                "objective_delta": None, "tolerance": None}
    tolerance = max(.01, abs(dispatch["clearing_objective"]) * 1e-6)
    if gap_solved:
        tolerance = max(tolerance,
                        abs(dispatch["clearing_objective"]) * gap_tolerance)
    delta = abs(pricing["clearing_objective"]
                - dispatch["clearing_objective"])
    return {
        "accept": bool(delta <= tolerance),
        "reason": "ACCEPTED" if delta <= tolerance else "OBJECTIVE_MISMATCH",
        "solver_status": int(pricing.get("solver_status", -1)),
        "objective_delta": float(delta),
        "tolerance": float(tolerance),
    }


def _certify_window(out, day, seconds, gap_tolerance):
    """Re-price the award and certify every committed bus, in place.

    The award's directions are frozen, so this is the same LP the window was
    priced with; re-solving keeps the certified dual and the settled dual one
    solve. A price that fails the magnitude bound or the perturbation probe is
    a failure the caller must not turn into a payoff.
    """
    if out.get("directions") is None:
        return
    model = ClearingModel(day, directions=out["directions"], exact=False,
                          seconds=seconds)
    try:
        pricing = model.solve(prices=True)
        if (int(pricing.get("solution_count", 0)) <= 0
                or "lmp_cny_mwh" not in pricing):
            out["failure"] = "PRICE_SOLVE_FAILED"
            return
        tolerance = max(.01, abs(out["dispatch"]["clearing_objective"]) * 1e-6)
        if out["gap_solved"]:
            tolerance = max(tolerance,
                            abs(out["dispatch"]["clearing_objective"])
                            * gap_tolerance)
        if not pricing.get("optimal"):
            verdict = price_acceptance(out["dispatch"], pricing,
                                       gap_solved=out["gap_solved"],
                                       gap_tolerance=gap_tolerance)
            out["price_solver_status"] = verdict["solver_status"]
            out["price_objective_delta"] = verdict["objective_delta"]
            out["price_tolerance"] = verdict["tolerance"]
            if not verdict["accept"]:
                out["price_reject_reason"] = verdict["reason"]
                out["failure"] = "PRICE_SOLVE_FAILED"
                return
            out["price_status"] = "SUBOPTIMAL"
            out["price_accepted_suboptimal"] = True
        elif (abs(pricing["clearing_objective"]
                  - out["dispatch"]["clearing_objective"]) > tolerance):
            out["failure"] = "PRICE_SOLVE_FAILED"
            return
        else:
            out["price_status"] = "OPTIMAL"
            out["price_accepted_suboptimal"] = False
        buses = sorted({day.network.slack, *(u.bus for u in day.storage)})
        certification = certify_prices(
            day, model, pricing,
            periods=range(min(BLOCK_SIZE, day.periods)), buses=buses)
    finally:
        model.close()
    out["pricing"] = pricing
    out["price_retried"] = bool(out.get("price_retried")
                                or pricing.get("price_retried", False))
    out["price_magnitude"] = certification["magnitude"]
    out["price_probes"] = certification["probes"]
    out["price_qualification"] = certification["qualification"]
    if not certification["magnitude"]["passed"]:
        out["failure"] = "PRICE_UNQUALIFIED_MAGNITUDE"
    elif certification["qualification"] not in PASSING:
        out["failure"] = "PRICE_UNQUALIFIED_STABILITY"
    else:
        out["direction_unstable"] = not directions_consistent(
            out["directions"], out["idle"], pricing)


def clear_window_v8(day, *, seconds=120.0, gap_tolerance=0.0):
    """`rl_da_env.clear_window` with the suboptimal-pricing rule beside it.

    After the award is priced, the committed periods' bus prices are certified
    (magnitude and perturbation stability). A window whose prices fail is
    returned with a failure code so the caller aborts before any payoff or
    replay write. A relaxed-gap `DIRECTIONS_FAILED` is retried once at the
    certified gap: a rounded binary can leave a leg a few e-6 above zero while
    reporting it shut, and the certified solve is the arbiter. The legs are
    never zeroed by hand.
    """
    out = clear_window(day, seconds=seconds, gap_tolerance=gap_tolerance)
    if out["failure"] == "DIRECTIONS_FAILED" and gap_tolerance > 0.0:
        certified = clear_window(day, seconds=seconds, gap_tolerance=0.0)
        if certified["failure"] is None:
            out = certified
    out.setdefault("price_status", None)
    out.setdefault("price_accepted_suboptimal", False)
    out.setdefault("price_objective_delta", None)
    out.setdefault("price_tolerance", None)
    out.setdefault("price_solver_status", None)
    out.setdefault("price_reject_reason", None)
    if out["failure"] not in (None, "PRICE_SOLVE_FAILED"):
        return out
    if out["failure"] == "PRICE_SOLVE_FAILED":
        verdict = price_acceptance(out["dispatch"], out["pricing"],
                                   gap_solved=out["gap_solved"],
                                   gap_tolerance=gap_tolerance)
        out["price_solver_status"] = verdict["solver_status"]
        out["price_objective_delta"] = verdict["objective_delta"]
        out["price_tolerance"] = verdict["tolerance"]
        if not verdict["accept"]:
            out["price_reject_reason"] = verdict["reason"]
            return out
        out["failure"] = None
        out["price_status"] = "SUBOPTIMAL"
        out["price_accepted_suboptimal"] = True
        out["direction_unstable"] = not directions_consistent(
            out["directions"], out["idle"], out["pricing"])
    _certify_window(out, day, seconds, gap_tolerance)
    if out["failure"] is None and out["price_status"] is None:
        out["price_status"] = "OPTIMAL"
    if out["failure"] is None:
        out["physical_audit"] = physical_audit(day, out["pricing"])
        out["ac_replay"] = ac_replay(day, out["pricing"])
        if not out["physical_audit"]["passed"]:
            out["failure"] = "PHYSICAL_AUDIT_FAILED"
        elif not out["ac_replay"]["passed"]:
            out["failure"] = "AC_REPLAY_FAILED"
    return out


class LocalDABiddingEnvV8(BiddingEnv):
    """A day of 24 blocks, each a cleared window of one library pair."""

    def __init__(self, *, seconds=120.0, roll_horizon=ROLL_HORIZON,
                 gap_tolerance=GAP_TOLERANCE):
        super().__init__(storage_agents(), None, roll_horizon=roll_horizon,
                         obs_spec=OBS_V7, action_spec=ACTION_STORAGE_QUOTE_V8)
        self.seconds = float(seconds)
        self.gap_tolerance = float(gap_tolerance)

    @property
    def agent_names(self):
        return [a.name for a in self.rl_agents]

    def reset(self, pair):
        self.pair = pair
        self._last_result = None
        self._last_base_result = None
        self._prev_block_actions = None
        self._prev_block_index = None
        self.block_idx = 0
        self.gap_solved_blocks = 0
        self.price_retried_blocks = 0
        self.suboptimal_price_blocks = 0
        self.prev_soc = {nm: SOC0 for nm in self.agent_names}
        self.hist_lmp = deque(maxlen=self.T)
        self.bus_lmp_history = {nm: [] for nm in self.agent_names}
        self.probe_records = []
        # The committed periods of every block, kept for the day settlement.
        self._block_records = []
        self.day_settlement = None
        self.block_settlement = None
        self.day_activity = None
        for fc in self.forecasters.values():
            fc._ema = None
            fc._history = []
        self.current_actions = self._default_actions()
        slr = self._compute_system_load_re_ratio(0)
        return {a.name: self._get_agent_obs(
                    a, 0, None, PRICE_REF_CNY_MWH, slr,
                    *self._compute_opponent_features(a.name))
                for a in self.rl_agents}

    def _record_committed(self, day, result, n_commit):
        """Keep one block's awarded committed periods for the day settlement."""
        pricing = result["pricing"]
        self._block_records.append({
            "lmp": np.asarray(pricing["lmp_cny_mwh"], float)[:n_commit],
            "generation": {
                g.name: np.asarray(pricing["generation"][g.name], float)[:n_commit]
                for g in day.generators},
            "charge": {
                u.name: np.asarray(pricing["charge"][u.name], float)[:n_commit]
                for u in day.storage},
            "discharge": {
                u.name: np.asarray(pricing["discharge"][u.name], float)[:n_commit]
                for u in day.storage},
            "energy": {
                u.name: np.asarray(pricing["energy"][u.name], float)[:n_commit + 1]
                for u in day.storage},
            "pcc_mw": np.asarray(pricing["pcc_mw"], float)[:n_commit],
        })

    def _settle_committed_day(self):
        """Settle the concatenated committed periods with the v8 module.

        The secondary price limit is a series property of the day, so the
        settlement is computed once on the 96 committed periods, not per
        training window. `block_settlement` is that day ledger decomposed by
        block; the last block carries the day-end inventory change.
        """
        if not self._block_records:
            return None
        full = window_day_v8(
            self.pair, 0, self.T,
            soc={nm: SOC0 for nm in self.agent_names},
            quotes={nm: np.array(REWARD_REFERENCE_QUOTE, dtype=float)
                    for nm in self.agent_names})

        def joined(key):
            return {nm: np.concatenate([r[key][nm] for r in self._block_records])
                    for nm in self.agent_names}

        energy = {}
        for nm in self.agent_names:
            paths = [r["energy"][nm] for r in self._block_records]
            energy[nm] = np.concatenate(
                [paths[0]] + [path[1:] for path in paths[1:]])
        charge, discharge = joined("charge"), joined("discharge")
        ledger = settle_blocks_v8(
            full,
            lmp=np.concatenate([r["lmp"] for r in self._block_records], axis=0),
            generation={
                g.name: np.concatenate(
                    [r["generation"][g.name] for r in self._block_records])
                for g in full.generators},
            charge=charge, discharge=discharge, energy=energy,
            pcc_mw=np.concatenate([r["pcc_mw"] for r in self._block_records]),
            inventory_price_cny_mwh=float(full.external_price_cny_mwh[-1]),
            block_periods=[len(r["lmp"]) for r in self._block_records])
        self.day_settlement = ledger
        self.block_settlement = [dict(block["units"])
                                 for block in ledger["blocks"]]
        self.day_activity = {
            nm: {"trading_periods": int(((charge[nm] > 1e-9)
                                         | (discharge[nm] > 1e-9)).sum()),
                 "charge_periods": int((charge[nm] > 1e-9).sum()),
                 "discharge_periods": int((discharge[nm] > 1e-9).sum())}
            for nm in self.agent_names}
        return ledger

    def _settlement_info(self, ledger):
        """The day settlement fields the trainer and validator record."""
        return {
            "per_block": [dict(block) for block in self.block_settlement],
            "cash_profit": {nm: ledger["units"][nm]["net_cash_cny"]
                            for nm in self.agent_names},
            "degradation": {nm: ledger["units"][nm]["degradation_cny"]
                            for nm in self.agent_names},
            "terminal_inventory": {
                nm: ledger["units"][nm]["inventory_value_cny"]
                for nm in self.agent_names},
            "economic_payoff": {
                nm: ledger["units"][nm]["economic_payoff_cny"]
                for nm in self.agent_names},
            "activity": self.day_activity,
        }

    def _compute_obs_features(self, agent, block_idx, hist_lmp, avg_lmp_hist,
                              system_load_re_ratio=1.0, avg_other_dev=0.0,
                              all_dev_std=0.0):
        feats = super()._compute_obs_features(
            agent, block_idx, hist_lmp, avg_lmp_hist, system_load_re_ratio,
            avg_other_dev, all_dev_std)
        history = self.bus_lmp_history[agent.name]
        last = history[-1] if history else PRICE_REF_CNY_MWH
        average = float(np.mean(history)) if history else PRICE_REF_CNY_MWH
        feats["lmp_bus_norm"] = float(
            np.clip(last / PRICE_REF_CNY_MWH, -1., 3.))
        feats["avg_lmp_bus_hist_norm"] = float(
            np.clip(average / PRICE_REF_CNY_MWH, -1., 3.))
        return feats

    def _update_price_history(self, result, n_commit):
        if result is None:
            return
        super()._update_price_history({"lmp": result["lmp_cny_mwh"]}, n_commit)
        prices = np.asarray(result["lmp_cny_mwh"], dtype=float)[:n_commit]
        for a in self.rl_agents:
            self.bus_lmp_history[a.name].extend(
                float(p) for p in prices[:, a.bus])

    def probe_block(self, block=PROBE_BLOCK):
        """Probe one block's prices and return the record, never an abort."""
        t_start = block * BLOCK_SIZE
        t_end = min(t_start + self.roll_horizon, self.T)
        quotes = {a.name: np.array([self.current_actions[a.name][name][t_start]
                                    for name in self.spec_for(a).action_names])
                  for a in self.rl_agents}
        day = window_day_v8(self.pair, t_start, t_end, soc=self.prev_soc,
                            quotes=quotes)
        try:
            output = certify_day(day, seconds=self.seconds)
        except Exception:
            output = {}
        qualified = bool(output.get("qualified_for_settlement", False))
        return {"date": self.pair["load_date"],
                "block": block,
                "price_qualification": output.get("price_qualification"),
                "qualified_for_settlement": qualified,
                "failure": None if qualified else "PROBE_FAILED"}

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

        reference_quotes = {nm: np.array(REWARD_REFERENCE_QUOTE, dtype=float)
                            for nm in self.agent_names}
        reference_day = window_day_v8(self.pair, t_start, t_end,
                                      soc=self.prev_soc,
                                      quotes=reference_quotes)
        reference = clear_window_v8(reference_day, seconds=self.seconds,
                                    gap_tolerance=self.gap_tolerance)
        self._last_base_result = reference
        if reference["failure"] is not None:
            raise EpisodeClearingError(REFERENCE_FAILURE,
                                       self.pair["load_date"], block)
        self.price_retried_blocks += int(
            result["price_retried"] or reference["price_retried"])
        self.suboptimal_price_blocks += int(
            result["price_accepted_suboptimal"]
            or reference["price_accepted_suboptimal"])

        if block == PROBE_BLOCK:
            self.probe_records.append(self.probe_block(block))

        pricing = result["pricing"]
        payoffs = block_payoffs(day, result["dispatch"],
                                pricing["lmp_cny_mwh"], n_commit)
        reference_payoffs = block_payoffs(
            reference_day, reference["dispatch"],
            reference["pricing"]["lmp_cny_mwh"], n_commit)
        payoff = {nm: row["economic_payoff_cny"]
                  for nm, row in payoffs.items()}
        reference_payoff = {nm: row["economic_payoff_cny"]
                            for nm, row in reference_payoffs.items()}
        charge_mwh = {nm: row["charge_mwh"] for nm, row in payoffs.items()}
        discharge_mwh = {nm: row["discharge_mwh"] for nm, row in payoffs.items()}
        inventory = {nm: 0.0 for nm in payoffs}
        if t_start + n_commit == self.T:
            inventory = inventory_value(day, result["dispatch"],
                                        e0_mwh=E_MAX_MWH * SOC0)
            reference_inventory = inventory_value(
                reference_day, reference["dispatch"], e0_mwh=E_MAX_MWH * SOC0)
            for nm, value in inventory.items():
                payoff[nm] += value
                reference_payoff[nm] += reference_inventory[nm]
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
        if t_start + n_commit == self.T:
            settlement = self._settlement_info(self._settle_committed_day())
        # `baseline_payoff` is the same state-only reference under the key the
        # shared `train_day` reads; it is not the per-agent counterfactual.
        info = {"payoff": payoff,
                "raw_payoff": payoff,
                "settlement": settlement,
                "baseline_payoff": reference_payoff,
                "reference_payoff": reference_payoff,
                "reference_quote": list(REWARD_REFERENCE_QUOTE),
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
        return obs, dict(payoff), done, info
