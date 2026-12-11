# M5: economic benchmarks, version 2

Date: 2026-11-25. Scope: four baselines a V8 storage quote is judged against —
the V7 truthful arm as a historical reference, a cost basis, an
opportunity-cost basis, and a perfect-foresight upper bound — plus the one
settlement net-revenue definition every comparison uses.

Implementation: `src/local_da_benchmark_v8.py` (three benchmark functions) and
`src/local_da_settlement_v8.py` (the ledger). Tests:
`tests/test_local_da_benchmark_v8.py` (7, all passing) and
`tests/test_local_da_settlement_v8.py`. Measurements: the ten validation days,
walked truthfully by `reports/v8/prototype/measure_m4.py` and priced by
`reports/v8/prototype/measure_m5.py`.

Verdicts as in `.claude/rules/reporting.md`.

## 0. Answers

| # | Question | Answer | Status |
| --- | --- | --- | --- |
| 1 | Is the V7 truthful arm kept? | Yes, unchanged, as a historical reference only. It is reproduced by the same window walk at truthful quotes; its ten-day fleet payoff is −46.4 CNY/day at raw duals. | PASS |
| 2 | Is there a cost basis that includes efficiency and wear? | Yes: `cost_basis_ask` = `p/(η_c η_d) + wear·(1 + 1/(η_c η_d))` = `p/0.8464 + 218.2`. At the declared external price it runs 281–680 CNY/MWh over the ten days (mean 574). | PASS |
| 3 | Is there an opportunity-cost basis with SOC, terminal constraints and future revenue? | Yes: `water_values` runs a backward dynamic program over the day's **forecast** curve (the declared external price) with SOC bounds, one leg at a time, and the terminal stock valued at the declared inventory price. Its median ask is 417–643 across days (mean 549), above the day's realised sale price on all ten. | PASS |
| 4 | Is perfect foresight confined to an offline upper bound? | Yes: `perfect_foresight` runs the same program on the **realised** storage-bus LMP and is labelled an upper bound in the module docstring, in the function docstring and here. It is not a policy and is never used for selection. | PASS |
| 5 | Is there one settlement net-revenue definition? | Yes: `local_da_accounting.unit_cash`'s `economic_payoff_cny` — revenue minus purchase minus wear plus the terminal inventory change — evaluated at the settlement prices of M4. No module computes a second form. | PASS |
| 6 | Is the causal forecast really causal? | Yes: `water_values` reads `DayAheadInput.external_price_cny_mwh`, the day's declared external price, and never the realised nodal LMP; the realised price is used only by the hindsight bound. | PASS |

The number to keep: **the fleet's realised sale price (281–412 CNY/MWh)
sits below the opportunity-cost ask on all ten validation days**, by 129–277;
and below the cost-basis ask at the day's declared external price on nine of
ten, by 158–297. The exception is 2021-12-14: its declared external curve is
cheap for most of the day (mean 192, median period 53) while the day cleared
higher (realised sale 327), so the forward cost basis (281) lands below the
realised sale. The opportunity basis, which prices the stock at its best use
over the whole curve, stays above on that day too (557).

Stored energy sold at the cleared price does not recover its round-trip cost
on this library. The fleet's negative truthful payoff in M4 is nonetheless
mostly the valuation of the initial stock it liquidates plus the settlement
clamp, not a loss on the individual sales.

## 1. The V7 truthful arm, kept as a reference

The arm is the frozen protocol's baseline: truthful quotes every block, four
committed periods per window, carried SOC, terminal stock free and valued at the
last period's declared external price. It is not changed by anything in this
document and remains the denominator of every delta
(`counterfactual_eval`: `pi_ai − pi_baseline`).

Two reference values, both from the M4 walk:

* ten-day fleet payoff at raw duals: −464 CNY (−46.4/day);
* ten-day fleet payoff at settlement prices: −2033 CNY (−203.3/day).

## 2. The cost basis

For one delivered MWh: charge `1/(η_c η_d)` MWh of purchase, and move
`1 + 1/(η_c η_d)` MWh through the battery, so the declared wear is charged on
the discharged MWh and on the MWh bought to replace it.

```
ask_cost = p_buy / (η_c η_d) + wear * (1 + 1/(η_c η_d))
```

With `η_c = η_d = 0.92` and `wear = 100` CNY/MWh: `p_buy / 0.8464 + 218.2`.
`p_buy` is the day's declared external price curve, so the benchmark is
forward-looking, like a real declaration has to be. Over the ten days it runs
281–680 CNY/MWh (mean 574).

Measured, per day (median over the 96 periods, one median per unit averaged):

| Day | declared external mean | cost-basis ask (median) |
| --- | --- | --- |
| 2021-10-18 | 375 | 680 |
| 2021-11-12 | 362 | 643 |
| 2021-12-04 | 307 | 586 |
| 2021-12-06 | 295 | 588 |
| 2021-12-07 | 308 | 680 |
| 2021-12-08 | 292 | 632 |
| 2021-12-14 | 192 | 281 |
| 2021-12-21 | 176 | 440 |
| 2021-12-25 | 322 | 638 |
| 2021-12-30 | 248 | 571 |

The benchmark is a **floor on a profitable ask**, not a strategy: it ignores
the state of charge, future prices and the fact that most of the fleet's
purchase clears below the external price (M4: realised purchase 90.7). Its use
is to say when a quote is below any defensible cost.

## 3. The opportunity-cost basis

The object is the value of one stored MWh at the start of each period, which is
what a sale must cover. It is computed by a backward dynamic program over the
day:

* state: stored energy on a grid of 0.02 MWh between `soc_min·E` and
  `soc_max·E`;
* decision: charge and discharge power on 9 equal steps up to `power_mw`; every
  pair is searched and the optimum never opens both legs, matching the
  clearing's exclusivity;
* transition: the clearing's `E' = E + dt(η_c·c − d/η_d)`, with the continuation
  value interpolated linearly;
* cash: `p·(d − c) − wear·(c + d)`, period by period;
* terminal: `V_T(E) = inventory_price·E`, the declared price of the last
  period — free stock, valued, never pinned;
* the marginal value `λ_t = dV_t/dE` is read along the day's cleared energy
  path, so the benchmark is state-aware.

```
ask_opportunity = λ_t / η_d + wear * (1 + 1/(η_c η_d))
```

Rationale for the first term: delivering 1 MWh needs `1/η_d` MWh of stored
energy, which is worth `λ` per stored MWh. The wear term is the same two-leg
charge as in §2.

The price curve is the **forecast** — `external_price_cny_mwh`, the declared
exogenous price the market publishes before clearing — so the benchmark is
executable. Using the realised nodal LMP here would make it a hindsight bound,
which is §4's job.

Measured medians over the day: 417 (2021-12-21) to 643 (2021-12-06), mean 549.
They agree with the cost basis within 22% on nine of ten days and diverge on
2021-12-14 (281 vs 557). There the cost basis is the median of the period-wise
ask, and the declared curve's median period is cheap; the water value prices
the stock at its best use over the whole day, and that day's declared curve
peaks at 391 and ends at 370 against a mean of 192. The difference is exactly
the information the cost basis lacks — expected future prices, the terminal
constraint and the SOC position. (`INFERRED` from the measured λ series, whose
maximum on that day equals the terminal inventory price 369.9.)

## 4. The perfect-foresight upper bound

The same program, on the realised storage-bus LMP. It produces a full schedule
and its net revenue, computed with the settlement's own arithmetic (revenue −
purchase − wear + the terminal stock's change), so the bound is comparable with
a run's payoff.

Measured, fleet per day (four units):

| Day | perfect foresight | truthful (raw) | truthful (settled) | hindsight gap |
| --- | --- | --- | --- | --- |
| 2021-10-18 | 702 | −182 | −182 | 884 |
| 2021-11-12 | 30 | −373 | −373 | 404 |
| 2021-12-04 | 1388 | 583 | 551 | 805 |
| 2021-12-06 | 619 | −343 | −452 | 962 |
| 2021-12-07 | 635 | −268 | −452 | 902 |
| 2021-12-08 | 271 | −13 | −415 | 285 |
| 2021-12-14 | 630 | −442 | −560 | 1072 |
| 2021-12-21 | 416 | 284 | −235 | 132 |
| 2021-12-25 | 632 | 493 | 482 | 139 |
| 2021-12-30 | 509 | −203 | −397 | 712 |

The fleet could earn 583 CNY/day with hindsight on average, against −46 truthful.
That gap is not addressable headroom: the bound uses the day's realised prices
and a free initial stock, and it sizes the *most* any quote could be worth, not
what a causal policy can reach. Reported for scale only.

`shortcut:` the DP interpolates the continuation value linearly on a 0.02 MWh
grid with 9 power steps; on a sharp price spike the discretisation can miss up
to one step of arbitrage. The bound is therefore slightly loose (below the true
optimum) on spiky days; refine the grid if a gap this size becomes decision-
relevant.

## 5. The unified settlement net-revenue definition

There is one definition and one implementation:

```
net_revenue = revenue − purchase − wear + (E_end − E_0) * inventory_price
```

with revenue and purchase priced at the participant's settlement prices
(storage and generation at their own `nodal_post` bus price, load at the unified
settlement point price) and `inventory_price` the declared price of the last
period. It is `local_da_accounting.unit_cash`'s `economic_payoff_cny`, which the
training environment, `settle_day`, the hindsight bound and the M4 settlement
ledger all call; the settlement layer passes the adjusted prices, not a second
formula.

The one other `economic_payoff_cny` in `src/` is the old engine's
`da_market_settlement.py`, which is not a second definition: that market
requires terminal SOC equality, so its missing inventory term is exactly zero
on its own domain and the two forms agree there.

What it is **not**: the clearing objective (`clearing_objective`), a training
reward, or a social-welfare quantity. The research KPIs (`pi_ai`,
`pi_baseline`, `delta_pi`, `delta_pi_percent`, `p_delta_pi_positive`) are
defined on this payoff, never on the others.

The measured ten-day decompositions (M4 §2): under raw duals
`12,602 − 1,284 − 4,969 − 6,813 = −464`; under settlement prices
`12,618 − 2,869 − 4,969 − 6,813 = −2,033`. The terminal term is the same in both
because the inventory price is the declared external price, which the settlement
limits do not touch.

## 6. How the benchmarks read together

The comparison the claims rest on, per day (CNY/MWh; the cost and opportunity
columns are the four units' medians averaged):

| Day | fleet sale (volume-weighted) | cost-basis ask | opportunity ask |
| --- | --- | --- | --- |
| 2021-10-18 | 411.8 | 679.5 | 598.6 |
| 2021-11-12 | 365.4 | 643.5 | 642.1 |
| 2021-12-04 | 379.8 | 585.6 | 509.1 |
| 2021-12-06 | 379.5 | 587.7 | 643.1 |
| 2021-12-07 | 384.1 | 680.1 | 534.2 |
| 2021-12-08 | 371.0 | 631.7 | 544.2 |
| 2021-12-14 | 326.9 | 280.8 | 557.3 |
| 2021-12-21 | 281.5 | 439.7 | 417.2 |
| 2021-12-25 | 340.8 | 638.2 | 509.1 |
| 2021-12-30 | 344.4 | 571.4 | 537.3 |

| Benchmark | Ten-day fleet figure | Claim it supports |
| --- | --- | --- |
| truthful (raw) | −46.4/day | the baseline the delta is measured from |
| truthful (settled) | −203.3/day | the same baseline in the rule's ledger |
| cost basis | 281–680 CNY/MWh ask (mean 574) | a quote below this sells below any defensible cost |
| opportunity cost | 417–643 CNY/MWh ask (mean 549) | a quote below this forgoes a better use of the stock |
| perfect foresight | 583/day | the scale of the best conceivable day, not a target |

The truthful fleet's ten-day volume-weighted sale price is 354.7 CNY/MWh; the
opportunity-cost ask sits above it on all ten days (by 129–277) and the
cost-basis ask on nine of ten. On this library, a truthful declaration prices
storage at or below its own marginal cost. That is the economic reading behind
V7's zero-bounded delta (`docs/2026-11-25-truthful-headroom.md`) — `INFERRED`,
since it is an argument about incentive, not a measured policy result — and the
reason a V8 policy that only shades the price inside the box cannot be expected
to find profit: the profitable action on the measured days is to decline
low-priced sales (M3's refusal switch), not to shade them.

## 7. Not tested, and the risk each carries

| Item | Status | Risk |
| --- | --- | --- |
| The water value under a *learned* forecast | NOT_TESTED | the benchmark uses the declared external curve; a policy with a better forecast faces a different opportunity cost, so the ask is an upper bound on what a smarter unit should charge |
| A per-period terminal valuation | NOT_TESTED | the terminal stock is valued at the last period's price; a real unit may value it at the next day's expected price, which changes the day's last periods |
| The DP's discretisation error | NOT_TESTED | bounded by one power step and one SOC step, not measured; it makes the hindsight bound loose, never optimistic |
| The benchmarks on the test and holiday blocks | NOT_TESTED, deliberately | the data governance rules keep those blocks out of any measurement used for design |
