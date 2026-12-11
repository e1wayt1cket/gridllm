"""Clear one training block at a time on the local day-ahead engine.

A block is a window cut from a v3 library pair and cleared by
`local_da_clearing`: an exact complementary dispatch, then a conditional price
solve with the directions frozen. The payoff a unit receives here is the
settlement ledger's -- energy bought and sold at its own bus LMP, less the
declared throughput cost, plus once at day end its terminal stock valued at
the last external price -- not the clearing objective.

The baseline arm re-clears the same window with every unit's quote at its
truthful declaration. It is what the day reward is measured from, so the two
arms must describe identical bids: both quote exact Python floats, never the
float32 values a policy or `truthful_array()` hands over (a float32 0.4 is
greater than the device rating and the market refuses it).

The payoff here is a training signal, never a settlement claim: the physical
audits, AC replay and price probes that `local_da_clearing.clear_day` requires
before settlement are not run per block.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from da_quote_map_v5 import TRUTHFUL
from local_da_accounting import unit_cash
from local_da_clearing import ClearingModel, choose_directions, clear_day
from local_da_days import STORAGE_BUSES, window_day
from models import Agent, StorageSpec
from rl_env import PRICE_REF_CNY_MWH, BiddingEnv
from rl_spec_v7 import ACTION_STORAGE_QUOTE_V5, OBS_V7

BLOCK_SIZE = 4
N_BLOCKS = 24
ROLL_HORIZON = 20
PROBE_BLOCK = 11

E_MAX_MWH = 1.6
P_MAX_MW = 0.4
SOC0 = 0.5

FAILURE_CODES = ("CLEAR_INFEASIBLE", "CLEAR_UNPROVEN", "DIRECTIONS_FAILED",
                 "PRICE_SOLVE_FAILED", "BASELINE_INFEASIBLE")
#: The relative gap a training window may leave uncertified. The exact model
#: demands a 1e-6 relative and 0.001 CNY absolute gap, which some shaded-quote
#: windows cannot certify inside the solver's time limit even though they hold
#: a feasible incumbent. A training payoff may be read off that incumbent when
#: its own reported gap is inside this bound; the settlement and audit paths
#: pass 0.0 and keep demanding the certified optimum. The bound is handed to the
#: solver as its own stopping rule, so a window certifies to 1% and stops there
#: instead of spending the time limit closing a gap the settlement already
#: accepts.
GAP_TOLERANCE = 0.01
#: A reported gap above this separation means the dispatch stopped on a relaxed
#: tolerance rather than on the 1e-6 request, whose own reported gap is bounded
#: by MIPGapAbs over the objective on these magnitudes.
CERTIFIED_GAP = 1e-4


class EpisodeClearingError(RuntimeError):
    """A block the market could not clear, price, or compare against."""

    def __init__(self, failure_code, date, block):
        super().__init__(f"{failure_code} on {date} block {block}")
        self.failure_code = failure_code
        self.date = date
        self.block = block


def directions_consistent(directions, idle, pricing, *, tolerance=1e-6):
    """Whether a priced dispatch opens exactly the leg the exact one did.

    On an idle period the exact dispatch used neither leg, so the priced one
    must too; on an active period it must open the leg the direction names.

    The pricing construction closes both legs on an idle period, so the idle
    half of the check confirms that and cannot fail; the active half reports a
    priced optimum that opened a different leg than the award.
    """
    for name, direction in directions.items():
        charge = np.asarray(pricing["charge"][name], dtype=float)
        discharge = np.asarray(pricing["discharge"][name], dtype=float)
        idle_mask = np.asarray(idle[name], dtype=bool)
        if (np.any(np.abs(charge[idle_mask]) > tolerance)
                or np.any(np.abs(discharge[idle_mask]) > tolerance)):
            return False
        active = ~idle_mask
        if np.any(np.sign(charge[active] - discharge[active])
                  != np.asarray(direction)[active]):
            return False
    return True


def clear_window(day, *, seconds=120.0, gap_tolerance=0.0):
    """Clear one window, then re-solve it with its directions frozen.

    `gap_tolerance` accepts a dispatch whose optimality the solver did not
    certify but whose own reported gap is inside the bound; 0.0 demands the
    certificate. `gap_solved` records which one happened.
    """
    output = {"dispatch": None, "pricing": None, "directions": None,
              "idle": None, "failure": None, "direction_unstable": False,
              "gap_solved": False, "price_retried": False}
    exact = ClearingModel(day, exact=True, seconds=seconds,
                          mip_gap=gap_tolerance or 1e-6)
    try:
        dispatch = exact.solve()
    finally:
        exact.close()
    output["dispatch"] = dispatch
    certified = dispatch["optimal"]
    if not certified and gap_tolerance > 0.0 and dispatch["solution_count"] > 0:
        certified = (float(dispatch.get("optimality_gap", np.inf))
                     <= gap_tolerance)
    # A dispatch that stopped on the relaxed tolerance is known to that gap and
    # not to the 1e-6 request, so the pricing comparison widens with it.
    relaxed = float(dispatch.get("optimality_gap", 0.0)) > CERTIFIED_GAP
    output["gap_solved"] = bool(certified and (relaxed or not dispatch["optimal"]))
    if not certified:
        output["failure"] = ("CLEAR_UNPROVEN" if dispatch["solution_count"]
                             else "CLEAR_INFEASIBLE")
        return output
    try:
        # Idle periods keep both legs closed: the award used neither, so the
        # price is the marginal price of the award rather than of a leg the
        # construction happened to leave open.
        directions, idle = choose_directions(dispatch, idle_direction=0)
    except ValueError:
        output["failure"] = "DIRECTIONS_FAILED"
        return output
    output["directions"], output["idle"] = directions, idle
    pricing_model = ClearingModel(day, directions=directions, exact=False,
                                  seconds=seconds)
    try:
        pricing = pricing_model.solve(prices=True)
    finally:
        pricing_model.close()
    output["pricing"] = pricing
    output["price_retried"] = bool(pricing.get("price_retried", False))
    if not pricing["optimal"] or "lmp_cny_mwh" not in pricing:
        output["failure"] = "PRICE_SOLVE_FAILED"
        return output
    # The conditional solve must reproduce the dispatch's objective, on the
    # same tolerance `clear_day` uses; otherwise its prices describe another
    # dispatch. Both objectives are already in hand, so this costs no solve.
    # A dispatch accepted inside `gap_tolerance` is known only to that gap, so
    # the same bound separates the two objectives it is compared by.
    tolerance = max(.01, abs(dispatch["clearing_objective"]) * 1e-6)
    if output["gap_solved"]:
        tolerance = max(tolerance,
                        abs(dispatch["clearing_objective"]) * gap_tolerance)
    if (abs(pricing["clearing_objective"] - dispatch["clearing_objective"])
            > tolerance):
        output["failure"] = "PRICE_SOLVE_FAILED"
        return output
    # A priced leg that differs from the award's is an alternate optimum of a
    # model whose feasible set contains the award: the settlement bills the
    # award's own quantities, so the flag is recorded rather than failed.
    output["direction_unstable"] = not directions_consistent(
        directions, idle, pricing)
    return output


def block_payoffs(day, dispatch, price, n_commit):
    """The settlement ledger over a window's committed periods, per unit.

    The award is the exact complementary dispatch's own legs and the price is
    the conditional re-solve's bus LMP: pricing only prices, so settling the
    priced solve's legs instead would bill a dispatch the market never
    awarded. This is the ledger's arithmetic done locally, not
    `local_da_accounting.settle_day`, which refuses a day that has not passed
    the settlement qualification audits.
    """
    payoffs = {}
    for unit in day.storage:
        name = unit.name
        payoffs[name] = unit_cash(
            day, unit,
            charge=np.asarray(dispatch["charge"][name], dtype=float)[:n_commit],
            discharge=np.asarray(dispatch["discharge"][name], dtype=float)[:n_commit],
            price=np.asarray(price, dtype=float)[:n_commit, unit.bus])
    return payoffs


def inventory_value(day, dispatch, *, e0_mwh):
    """Terminal stock valued at the day's last external price, per unit.

    The stock is the dispatched energy path, not the pricing model's. The
    initial stock is passed in rather than read from the window, so a window
    cut from mid-day measures the day against the same declared starting
    energy instead of the SOC it happened to inherit.
    """
    price = float(np.asarray(day.external_price_cny_mwh, dtype=float)[-1])
    return {unit.name: (float(dispatch["energy"][unit.name][-1]) - e0_mwh)
            * price for unit in day.storage}


def carried_soc(energy_mwh, unit, *, e_max=E_MAX_MWH):
    """The state a block leaves, held inside the unit's declared band.

    A solve can return a state a fraction outside the band. The next window
    inherits the edge rather than the wobble, because `validate_day` refuses a
    device whose initial SOC is outside its own declared band.
    """
    carried = float(energy_mwh) / e_max
    return min(max(carried, unit.storage.soc_min), unit.storage.soc_max)


def abort_count(records):
    """Aborted episodes in a round, and whether that round is degraded.

    A round is degraded at the boundary of one abort in twenty episodes: the
    share is compared with a non-strict >= because 1/20 is exactly 0.05, and a
    strict > would call that boundary clean.
    """
    episodes = len(records)
    aborts = sum(1 for record in records if record.get("abort"))
    return {"episodes": episodes, "aborts": aborts,
            "degraded": episodes > 0 and aborts / episodes >= 0.05}


def storage_agents():
    """The four independent batteries the local market clears, with no load."""
    return [Agent(name=f"ESS{bus}", bus=bus, is_prosumer=False,
                  load_forecast=np.zeros(96), pv_forecast=np.zeros(96),
                  load_real=np.zeros(96), pv_real=np.zeros(96),
                  bid_value=0., offer_cost=0.,
                  storage=StorageSpec(e_max=E_MAX_MWH, p_ch_max=P_MAX_MW,
                                      p_dis_max=P_MAX_MW, eta_ch=.92,
                                      eta_dis=.92, soc0=SOC0, soc_min=.1,
                                      soc_max=.9),
                  participant_type="storage")
            for bus in STORAGE_BUSES]


class LocalDABiddingEnv(BiddingEnv):
    """A day of 24 blocks, each a cleared window of one library pair."""

    def __init__(self, *, seconds=120.0, roll_horizon=ROLL_HORIZON,
                 gap_tolerance=GAP_TOLERANCE):
        super().__init__(storage_agents(), None, roll_horizon=roll_horizon,
                         obs_spec=OBS_V7, action_spec=ACTION_STORAGE_QUOTE_V5)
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
        # Blocks this day whose dispatch was accepted inside the gap bound
        # rather than certified; the caller records the count per episode.
        self.gap_solved_blocks = 0
        self.price_retried_blocks = 0
        self.prev_soc = {nm: SOC0 for nm in self.agent_names}
        self.hist_lmp = deque(maxlen=self.T)
        self.bus_lmp_history = {nm: [] for nm in self.agent_names}
        self.probe_records = []
        for fc in self.forecasters.values():
            fc._ema = None
            fc._history = []
        self.current_actions = self._default_actions()
        slr = self._compute_system_load_re_ratio(0)
        return {a.name: self._get_agent_obs(
                    a, 0, None, PRICE_REF_CNY_MWH, slr,
                    *self._compute_opponent_features(a.name))
                for a in self.rl_agents}

    def _compute_obs_features(self, agent, block_idx, hist_lmp, avg_lmp_hist,
                              system_load_re_ratio=1.0, avg_other_dev=0.0,
                              all_dev_std=0.0):
        """The inherited features plus this unit's own bus-price history."""
        feats = super()._compute_obs_features(
            agent, block_idx, hist_lmp, avg_lmp_hist, system_load_re_ratio,
            avg_other_dev, all_dev_std)
        history = self.bus_lmp_history[agent.name]
        last = history[-1] if history else PRICE_REF_CNY_MWH
        # No committed period yet reads as the frozen reference, the same
        # no-history convention the inherited price features use.
        average = float(np.mean(history)) if history else PRICE_REF_CNY_MWH
        feats["lmp_bus_norm"] = float(
            np.clip(last / PRICE_REF_CNY_MWH, -1., 3.))
        feats["avg_lmp_bus_hist_norm"] = float(
            np.clip(average / PRICE_REF_CNY_MWH, -1., 3.))
        return feats

    def _update_price_history(self, result, n_commit):
        """Append the shared cross-node means, then each unit's own bus prices."""
        if result is None:
            return
        super()._update_price_history({"lmp": result["lmp_cny_mwh"]}, n_commit)
        prices = np.asarray(result["lmp_cny_mwh"], dtype=float)[:n_commit]
        for a in self.rl_agents:
            self.bus_lmp_history[a.name].extend(
                float(p) for p in prices[:, a.bus])

    def probe_block(self, block=PROBE_BLOCK):
        """Probe one block's prices and return the record, never an abort.

        The window is rebuilt from the quotes the day has committed for that
        block so the probe measures the quotes training actually clears, and
        the carried SOC is the block's own. A probe that fails is evidence
        about the day, not a reason to abort it: it is recorded and counted.
        """
        t_start = block * BLOCK_SIZE
        t_end = min(t_start + self.roll_horizon, self.T)
        quotes = {a.name: np.array([self.current_actions[a.name][name][t_start]
                                    for name in self.spec_for(a).action_names])
                  for a in self.rl_agents}
        day = window_day(self.pair, t_start, t_end, soc=self.prev_soc,
                         quotes=quotes)
        try:
            output = clear_day(day, seconds=self.seconds, price_probes=True)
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
            # Project into the declared box, as the parent does: a policy
            # output is a float32 in the box's units, and 0.4 rounds above the
            # device rating before the projection makes it exact.
            quotes[a.name] = np.array(
                [np.clip(act[i], *spec.bounds[name])
                 for i, name in enumerate(spec.action_names)])
            self._prev_block_actions[a.name] = {
                name: np.full(self.T, quotes[a.name][i])
                for i, name in enumerate(spec.action_names)}
            # The day's committed quotes, the same record the parent env keeps,
            # so the probe samples this block's bids rather than the defaults.
            for i, name in enumerate(spec.action_names):
                self.current_actions[a.name][name][t_start:t_end] = \
                    quotes[a.name][i]
        self._prev_block_index = block

        day = window_day(self.pair, t_start, t_end, soc=self.prev_soc,
                         quotes=quotes)
        result = clear_window(day, seconds=self.seconds,
                              gap_tolerance=self.gap_tolerance)
        self._last_result = result
        if result["failure"] is not None:
            raise EpisodeClearingError(result["failure"],
                                       self.pair["load_date"], block)
        self.gap_solved_blocks += int(result["gap_solved"])

        truthful = {nm: np.array(TRUTHFUL, dtype=float)
                    for nm in self.agent_names}
        base_day = window_day(self.pair, t_start, t_end, soc=self.prev_soc,
                              quotes=truthful)
        baseline = clear_window(base_day, seconds=self.seconds,
                                gap_tolerance=self.gap_tolerance)
        self._last_base_result = baseline
        if baseline["failure"] is not None:
            raise EpisodeClearingError("BASELINE_INFEASIBLE",
                                       self.pair["load_date"], block)
        self.price_retried_blocks += int(
            result["price_retried"] or baseline["price_retried"])

        if block == PROBE_BLOCK:
            self.probe_records.append(self.probe_block(block))

        pricing = result["pricing"]
        payoffs = block_payoffs(day, result["dispatch"],
                                pricing["lmp_cny_mwh"], n_commit)
        base_payoffs = block_payoffs(base_day, baseline["dispatch"],
                                     baseline["pricing"]["lmp_cny_mwh"],
                                     n_commit)
        payoff = {nm: row["economic_payoff_cny"]
                  for nm, row in payoffs.items()}
        baseline_payoff = {nm: row["economic_payoff_cny"]
                           for nm, row in base_payoffs.items()}
        charge_mwh = {nm: row["charge_mwh"] for nm, row in payoffs.items()}
        discharge_mwh = {nm: row["discharge_mwh"] for nm, row in payoffs.items()}
        inventory = {nm: 0.0 for nm in payoffs}
        if t_start + n_commit == self.T:
            inventory = inventory_value(day, result["dispatch"],
                                        e0_mwh=E_MAX_MWH * SOC0)
            base_inventory = inventory_value(
                base_day, baseline["dispatch"], e0_mwh=E_MAX_MWH * SOC0)
            for nm, value in inventory.items():
                payoff[nm] += value
                baseline_payoff[nm] += base_inventory[nm]
        # The raw state is reported for measurement; the carried state is the
        # clamped handoff the next window may inherit. Both come from the
        # dispatched path, the same one the award settles.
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

        info = {"payoff": payoff,
                "baseline_payoff": baseline_payoff,
                "soc_raw": raw_soc,
                "degradation_cny": {nm: row["degradation_cny"]
                                    for nm, row in payoffs.items()},
                "inventory_cny": inventory,
                "charge_mwh": charge_mwh,
                "discharge_mwh": discharge_mwh,
                "lmp": pricing["lmp_cny_mwh"][:n_commit],
                "directions": result["directions"],
                "direction_unstable": result["direction_unstable"]}
        return obs, dict(payoff), done, info
