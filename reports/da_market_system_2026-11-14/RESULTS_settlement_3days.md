# Three retained training days: clearing, pricing and settlement

Date: 2026-11-14. Mechanism `independent_da_v2`, capacity 2.0 MVAr,
voltage band 0.93-1.05, terminal SOC equal, uniform PF 0.8503,
degradation 80 CNY/MWh of throughput.

Scope: the reference bid case on each of the three retained load days.
The eight-case stress matrix in `da_market.stress_cases` was not run.

## Result

`PASS` — every day cleared, qualified its prices and settled.

| Date | Status | Price | V min | V max | Q peak | PCC peak | LMP mean | LMP range |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2022-12-18 | SETTLED | SMOOTH_PASS | 0.930 | 1.0462 | 1.176 | 3.433 | 107.31 | 29.78-609.79 |
| 2022-12-22 | SETTLED | SMOOTH_PASS | 0.930 | 1.0500 | 0.781 | 3.306 | 244.50 | 30.00-494.45 |
| 2022-12-25 | SETTLED | SMOOTH_PASS | 0.930 | 1.0500 | 2.000 | 4.718 | 204.84 | 30.00-417.39 |

Voltages are pu, Q in MVAr, PCC in MW, LMP in CNY/MWh.

## Dispatch and storage

| Date | Charge MWh | Discharge MWh | Trading unit-periods | Shed MWh | SOC MWh (start / min / max / end) |
| --- | ---: | ---: | ---: | ---: | --- |
| 2022-12-18 | 7.918 | 6.701 | 130 | 0 | 0.8 / 0.16 / 1.148 / 0.8 |
| 2022-12-22 | 8.383 | 7.095 | 139 | 0 | 0.8 / 0.16 / 1.44 / 0.8 |
| 2022-12-25 | 13.506 | 11.431 | 168 | 0 | 0.8 / 0.16 / 1.44 / 0.8 |

Charge exceeds discharge by the round-trip loss; every unit ends at its
initial energy, so the terminal-SOC pin holds in settlement as well as in
clearing.

## Settlement ledger, CNY

| Date | Consumer | External | Storage net | Renewables | Operator residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022-12-18 | 6604.46 | 2737.58 | 1671.84 | 1997.00 | 198.04 |
| 2022-12-22 | 17842.51 | 10878.94 | 2156.86 | 3873.74 | 932.97 |
| 2022-12-25 | 14565.02 | 4695.30 | 2369.17 | 3311.11 | 4189.44 |

`operator_residual` is the balancing term of the four-way closure, not a
profit.

Storage economic payoff per unit, CNY:

| Date | ESS9 | ESS14 | ESS17 | ESS27 |
| --- | ---: | ---: | ---: | ---: |
| 2022-12-18 | 126.85 | 113.42 | 107.52 | 154.36 |
| 2022-12-22 | 226.17 | 211.06 | 204.04 | 277.37 |
| 2022-12-25 | 105.68 | 58.85 | 39.18 | 170.58 |

At the earlier degradation of 100 CNY/MWh the same three days gave
53.83/40.41/34.51/80.97, 148.79/133.67/126.66/199.98 and
-25.00/-67.29/-80.84/48.68 respectively, so three units on 2022-12-25 lost
money. The quotes are inputs, not a strategy: a negative payoff reports that
the quoted spread does not clear the cycle cost on that day, not a defect.

## Observations that bound the claim

- The lower voltage bound binds exactly on all three days (0.930). These
  days are determined by the band rather than by the offer stack, so their
  prices are sensitive to tolerance and to the reactive capacity.
- On 2022-12-25 the external reactive unit is at its 2.000 MVAr ceiling, so
  the selected capacity is what makes that day feasible at all.
- The highest nodal price (609.79 on 2022-12-18) exceeds the declared
  0-600 CNY/MWh research range. That range constrains bids, not cleared
  prices; nothing here establishes that a rule-compliant price cap exists.
- The external price is the 电易电查 platform mean curve, paired cross-year
  with the load day (`cross_year_controlled_simulation`). It is not a
  measured daily clearing series. Every number above is a local market
  under a given external price scenario, not a Jiangsu market outcome.

## Changes under which this ran

- Degradation is 80 CNY/MWh of throughput, set by
  `da_market_data.DEGRADATION_CNY_MWH` and applied to every unit in
  `load_day`. It is a settlement charge only: the clearing objective reads the
  declared `StorageBid` quotes and never a unit's own cost. Each rerun
  reproduced its 100 CNY/MWh predecessor exactly in `status`,
  `voltage_min_pu`, `voltage_max_pu`, `external_q_peak_mvar`, `pcc_peak_mw`
  and `clearing_objective_cny`, and moved every payoff by 20 CNY/MWh times
  that unit's throughput. `context.json` now records `degradation_cny_mwh`.

- `MarketRules.external_q_capacity_mvar` default 1.20 -> 2.0, matching
  `config/independent_da.json` and `supply_capacity/selected.json`.
- `qualify_prices` takes an explicit `backend` and records it in every
  archived summary; the earlier `native`/`cutting` pair let `cutting=True`
  silently override `native=True`.
- The external-price contract is frozen in `MarketRules` and written into
  each run's context: exogenous marginal cost, linear import cost, equal
  import/export price, balance-dual LMP, conclusion label.

## Not tested

- `NOT_TESTED` — the stress matrix (per-unit zero quantity, all-zero
  quantity, extreme prices, one-sided quotes, small quantities, random
  legal quotes). Only the reference case ran.
- `NOT_TESTED` — 2022-12-25 against any capacity other than 2.0 MVAr.
- `NOT_TESTED` — the other 50 training days. Their load matrices were never
  built; under the fixed-source rule no candidate set retains more than
  three days.
- No training, no replay buffer, no checkpoint, no frozen file touched.

## Evidence

```
settlement_run_deg80_2022-12-18/2022-12-18/reference/{summary,settlement,result,context,rules}.json
settlement_run_deg80_2022-12-22/2022-12-22/reference/...
settlement_run_deg80_2022-12-25/2022-12-25/reference/...
```

The 100 CNY/MWh predecessor runs are retained unmodified at
`settlement_run_2022-12-18/`, `settlement_run/` and `settlement_run_2022-12-25/`.

`pytest tests/test_da_market_system.py` -> 7 passed.
