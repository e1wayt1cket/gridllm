"""Economic benchmarks for a storage quote: cost, opportunity cost, upper bound.

Three objects with three different claims:

* `cost_basis_ask` -- the ask that exactly recovers the round-trip purchase cost
  and the declared throughput wear of one delivered MWh. It ignores the state of
  charge and any future price, so it is a floor on a profitable ask, not a
  strategy.
* `water_values` -- the marginal value of the energy in the battery, from a
  dynamic program over the day's *forecast* price curve with the terminal stock
  valued at the declared inventory price. This is the opportunity cost the ask
  must cover, and it is state-aware by construction.
* `perfect_foresight` -- the same program run on the day's *realised* nodal
  price. It is an offline upper bound on what the fleet could earn, never an
  executable policy, because the realised price is not known when the quote is
  declared.

What the program models: one unit, 96 periods of `dt_hours`, energy discretized
on `step_mwh` with linear interpolation of the continuation value, power in
`levels` equal steps up to `power_mw` (every pair is searched; the optimum never
opens both legs, matching the clearing's exclusivity), SOC bounds enforced,
terminal stock free and valued at `inventory_price_cny_mwh`. Each approximated
transition is the standard backward pass on a grid; the interpolation error is
bounded by the curvature of the value function, not measured here.

The forecast used by `water_values` is the day's declared external price curve
(`DayAheadInput.external_price_cny_mwh`) -- an input the market publishes before
clearing -- and never the realised nodal LMP. That split is what keeps the
opportunity-cost ask executable and the upper bound offline.
"""

from __future__ import annotations

import numpy as np


def round_trip(unit):
    """The fraction of purchased energy that reaches the meter on discharge."""
    return unit.eta_charge * unit.eta_discharge


def cost_basis_ask(unit, buy_price):
    """Break-even discharge ask: buy the charge at `buy_price`, deliver 1 MWh.

    One delivered MWh needs `1 / (eta_c eta_d)` MWh of purchase and moves
    `1 + 1 / (eta_c eta_d)` MWh through the battery, so the declared wear is
    charged on both legs.
    """
    eta = round_trip(unit)
    buy_price = np.asarray(buy_price, dtype=float)
    return buy_price / eta + unit.degradation_cny_mwh * (1.0 + 1.0 / eta)


def _energy_grid(unit, step_mwh):
    low, high = unit.soc_min * unit.energy_mwh, unit.soc_max * unit.energy_mwh
    count = int(round((high - low) / step_mwh)) + 1
    return np.linspace(low, high, count)


def _backward(price, unit, *, dt, inventory_price_cny_mwh, grid, levels):
    """V_t on `grid` for every t, and the period-0 value function."""
    n = grid.size
    step = grid[1] - grid[0]
    powers = np.linspace(0.0, unit.power_mw, levels + 1)
    wear = unit.degradation_cny_mwh
    value = np.full((len(price) + 1, n), -np.inf)
    value[-1] = inventory_price_cny_mwh * grid
    for t in range(len(price) - 1, -1, -1):
        # Each (charge, discharge) pair moves the stock by `delta` MWh.
        delta = (unit.eta_charge * powers[:, None]
                 - powers[None, :] / unit.eta_discharge) * dt
        moved = grid[:, None, None] + delta[None, :, :]
        inside = (moved >= grid[0] - 1e-12) & (moved <= grid[-1] + 1e-12)
        continuation = np.interp(np.where(inside, moved, grid[0]),
                                 grid, value[t + 1], left=-np.inf, right=-np.inf)
        cash = (np.asarray(price[t], float) * (powers[None, :] - powers[:, None])
                - wear * (powers[None, :] + powers[:, None])) * dt
        candidate = np.where(inside, cash[None, :, :] + continuation, -np.inf)
        value[t] = candidate.max(axis=(1, 2))
    return value


def _marginal(value_row, grid, energy):
    """dV/dE at the given stock levels, interpolated from the grid gradient."""
    slope = np.diff(value_row) / (grid[1] - grid[0])
    centers = 0.5 * (grid[1:] + grid[:-1])
    return np.interp(energy, centers, slope, left=slope[0], right=slope[-1])


def water_values(price, unit, energy_path, *, inventory_price_cny_mwh, dt=0.25,
                 step_mwh=0.02, levels=8):
    """The value of one stored MWh at each period's start, along `energy_path`.

    `energy_path` holds the start-of-period stock in MWh and has one more entry
    than there are periods, matching the clearing's own energy array.
    """
    grid = _energy_grid(unit, step_mwh)
    value = _backward(price, unit, dt=dt,
                      inventory_price_cny_mwh=inventory_price_cny_mwh,
                      grid=grid, levels=levels)
    energy = np.asarray(energy_path, dtype=float)[:len(price)]
    return np.array([_marginal(value[t], grid, np.array([e]))[0]
                     for t, e in enumerate(energy)])


def perfect_foresight(price, unit, *, inventory_price_cny_mwh, soc_initial=0.5,
                      dt=0.25, step_mwh=0.02, levels=8):
    """The best a unit with hindsight could do on this price curve.

    Returns the schedule and its net revenue. The revenue is computed the same
    way the settlement computes it -- revenue minus purchase minus wear plus
    the terminal stock's value -- so the bound is comparable with a run's own
    payoff. Never use it as a policy: the realised price is an input.
    """
    grid = _energy_grid(unit, step_mwh)
    value = _backward(price, unit, dt=dt,
                      inventory_price_cny_mwh=inventory_price_cny_mwh,
                      grid=grid, levels=levels)
    powers = np.linspace(0.0, unit.power_mw, levels + 1)
    state = soc_initial * unit.energy_mwh
    charge, discharge, energy = [], [], [state]
    for t, p in enumerate(price):
        delta = (unit.eta_charge * powers[:, None]
                 - powers[None, :] / unit.eta_discharge) * dt
        moved = state + delta
        inside = (moved >= grid[0] - 1e-12) & (moved <= grid[-1] + 1e-12)
        continuation = np.interp(np.where(inside, moved, grid[0]),
                                 grid, value[t + 1], left=-np.inf, right=-np.inf)
        cash = (p * (powers[None, :] - powers[:, None])
                - unit.degradation_cny_mwh
                * (powers[None, :] + powers[:, None])) * dt
        score = np.where(inside, cash + continuation, -np.inf)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        charge.append(powers[i])
        discharge.append(powers[j])
        state = float(moved[i, j])
        energy.append(state)
    charge, discharge = np.array(charge), np.array(discharge)
    net = float((np.asarray(price, float) * (discharge - charge)).sum() * dt
                - unit.degradation_cny_mwh * (charge + discharge).sum() * dt
                + (energy[-1] - energy[0]) * inventory_price_cny_mwh)
    return {"charge_mw": charge, "discharge_mw": discharge,
            "energy_mwh": np.array(energy), "net_revenue_cny": net}
