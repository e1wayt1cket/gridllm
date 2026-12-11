# M4: market simulation fidelity against Jiangsu V2.2

Date: 2026-11-25. Scope: the day-ahead declaration, the storage quote
structure, the two settlement price limits and the declaration/execution time
structure of the Jiangsu spot rules (V2.2), against what this project's
clearing and settlement actually do.

Nothing frozen was edited, no formal training was launched, and no V7 artifact
was rewritten. The settlement layer is new code
(`src/local_da_settlement_v8.py`), tested in
`tests/test_local_da_settlement_v8.py`; the measurements come from offline
clearing of the ten validation days under the training protocol, by the
prototype `reports/v8/prototype/measure_m4.py`.

Verdict vocabulary follows `.claude/rules/reporting.md`: `PASS` (measured),
`FAIL` (measured contradiction), `INFERRED`, `NOT_TESTED`, `BLOCKED`.

## 0. Answers

| # | Question | Answer | Status |
| --- | --- | --- | --- |
| 1 | Does the code model the V2.2 declaration layer? | Partly. The quote is a legal single-segment curve (`第四十五条` band; `附件六 说明 1/2/4` shape under the reading that the declared quantity is the period's available capability, §9), but the declaration band used by the clearing is `0–600` (`local_da_days.window_day` positional argument), not the rule's `0–1500`, and the unit re-declares every 4 periods instead of declaring once on D-1. | FAIL (two gaps, measured in code) |
| 2 | Is the `200–1500` nodal settlement limit implemented? | Yes: `local_da_settlement_v8.settlement_prices_v8` clamps every node-period dual before anything else, `settle_day_v8` prices storage and generation on the clamped price and load on the unified price. 14 tests pass. | PASS |
| 3 | Is the `234.6–547.4` secondary limit implemented? | Yes, as the clause's rolling replacement with a solved substitute value, plus the proportional nodal adjustment on the replaced periods. On the ten validation days the 96-point unified mean is `247.9–410.9`, inside the band, so the limit never triggers and its effect is measured as zero. | PASS (implementation); the trigger path is tested synthetically, `NOT_TESTED` on a real day |
| 4 | Does the code follow the D-1 declaration / D-day execution time structure? | No. The rule declares once (`D-1 10:30`, `第四十二条`) and executes the cleared plan; the training environment re-quotes every 4 periods inside the day, so its "96 points" are 24 windows of one day, not one day-ahead series. | FAIL (fidelity gap, stated consequence in §6) |
| 5 | Is the charge-quote monotonicity contradiction recorded? | Yes, `第五十四条`'s body text against `附件六 说明 3`; recorded, not adjudicated. | BLOCKED (needs the rule's issuing authority or a published Q&A) |
| 6 | Are the dynamic daily declaration/settlement bands checked? | The rule's mechanism is documented (`第四十一条（6）`, `第一百七十六条`); which band was published on which day is not in this repository. | BLOCKED |

The one number that matters for V8: the nodal floor is not a corner case. On
the ten validation days **98.1% of the fleet's charging (13.88 of 14.16 MWh) is
bought at a bus price at or below 200**, so the clamp lifts the fleet's average
purchase price from 90.7 to 202.6 CNY/MWh while leaving the average sale price
almost unchanged (354.7 → 355.1). The fleet's ten-day payoff at the clearing's
own duals is −464 CNY and at settlement prices −2033 CNY. Every V7 payoff
number was measured without this limit.

## 1. The clause layer

| Rule | What it fixes | Where the project does it |
| --- | --- | --- |
| `第四十一条（6）`, `第一百七十六条` | D-1 09:30 the day's declaration and settlement price bands are published, and they are adjusted dynamically | not modelled; §8 |
| `第四十二条` | D-1 10:30 the day-ahead declaration closes; a missing declaration takes the default quote | not modelled; §6 |
| `第四十五条` | energy declaration band `[0, 1500]` CNY/MWh | the map (`da_quote_map_v8.LEGAL_CEILING`), not the clearing: `local_da_days.window_day` clears against `0–600` |
| `第五十四条` | grid-side storage declares a day charge and discharge quantity-price curve, one segment's start equals the previous segment's end, step ≥ 0.1 MW, first segment end ≥ 25% rated, last end = rated | the single-segment quote in `local_da_contracts.StorageBid` satisfies the shape for a 0.4 MW unit; the body text's monotonicity sentence contradicts `附件六`, §7 |
| `附件六 说明 1–6` | first start 0, last end = max capability, `N ≤ 10`, charge curve non-increasing, discharge non-decreasing, `min(discharge) > max(charge)`, both curves declared daily | `da_quote_map_v8.quote_curve_legal` applies the ordering to open legs; the map is single-segment so the within-curve monotonicity is vacuous |
| `第一百七十七条（一）`, annex item 6 | nodal settlement price `[200, 1500]` | `local_da_settlement_v8.NODAL_LOW/NODAL_HIGH`; §2 |
| `第一百七十七条（二）`, annex item 7 | 96-point unified settlement point mean `[234.6, 547.4]`, rolling extreme replacement, proportional nodal adjustment | `local_da_settlement_v8.secondary_limited` / `settlement_prices_v8`; §3 |
| `第七条`-style definition | unified settlement point price: generation-side weighted, declared cleared energy day-ahead | `local_da_settlement_v8.unified_settlement_price`; §4 |

Two gaps in the table are code facts, not readings:

* the clearing's own declaration band is `local_da_days.window_day`'s positional
  `0., 600.` — the third literal of three (map, action spec, clearing band) that
  M3 already identified;
* the storage quote has no segment structure, so `N ≤ 10` never binds and a
  multi-segment curve cannot be declared at all.

## 2. The nodal clamp

Implementation (`src/local_da_settlement_v8.py`):

* `settlement_prices_v8` clamps the dual matrix first: `nodal = clip(raw, 200,
  1500)`;
* the unified series is built from the clamped nodal prices (§4), so the
  secondary limit sees settlement prices and not raw duals;
* `settle_day_v8` prices storage (charge, discharge and the terminal inventory)
  and generation revenue at each unit's own bus `nodal_post`, the load at the
  unified price, and the gateway at its declared external price.

Measured on the ten validation days (96 periods × 33 nodes each):

| Day | node-periods below 200 | periods with a storage bus at the floor | fleet charge at the floor |
| --- | --- | --- | --- |
| 2021-10-18 | 0 | 0 | 0.00 of 0.13 MWh |
| 2021-11-12 | 0 | 0 | 0.00 of 0.00 MWh |
| 2021-12-04 | 231 | 7 | 0.47 of 0.48 MWh |
| 2021-12-06 | 166 | 5 | 1.26 of 1.39 MWh |
| 2021-12-07 | 627 | 19 | 2.02 of 2.02 MWh |
| 2021-12-08 | 726 | 22 | 4.04 of 4.04 MWh |
| 2021-12-14 | 1650 | 50 | 1.51 of 1.51 MWh |
| 2021-12-21 | 1272 | 38 | 3.13 of 3.13 MWh |
| 2021-12-25 | 231 | 7 | 0.08 of 0.08 MWh |
| 2021-12-30 | 330 | 10 | 1.37 of 1.37 MWh |

The floor binds whenever the fleet charges at all, and it binds on the whole
volume: the fleet charges precisely when the bus price is low, which is exactly
what the floor lifts. Over the ten days the volume-weighted purchase price is
90.7 CNY/MWh raw and 202.6 settled; the volume-weighted sale price is 354.7 raw
and 355.1 settled. The asymmetry is the mechanism: the fleet buys in the
periods the floor protects and sells in the periods it does not.

The ten-day ledger:

| Item | Raw duals | Settlement prices |
| --- | --- | --- |
| Revenue | 12,602 | 12,618 |
| Purchase | 1,284 | 2,869 |
| Wear (both legs, 100 CNY/MWh) | 4,969 | 4,969 |
| Terminal inventory change | −6,813 | −6,813 |
| **Fleet payoff** | **−464** | **−2,033** |

Every day's ledger closes: `settle_day_v8` returns
`cash_closure_residual_cny`, and its ten-day maximum is 0.0 (the identity is
written so it cannot drift).

The negative level is dominated by the terminal term, not by the sale margin:
the fleet ends each day with less stored energy than it starts (it liquidates
its free initial stock), and the ledger values that decrease at the last
period's declared external price. Stated because it is easy to misread: the
truthful fleet sells at a price above its *realised* round-trip break-even
(354.7 against 325.4) and still books a negative payoff.

## 3. The secondary limit

Implementation, in clause order:

1. the 96-point series of the unified settlement point price (§4);
2. if the arithmetic mean is above 547.4 or below 234.6, replace the extreme
   with the next one and re-check, rolling, until the mean crosses the bound;
3. the substitute value for the replaced set is solved so the mean equals the
   bound exactly;
4. the replaced periods' generation-side nodal prices are scaled by the same
   ratio (`adjusted / original`, per period).

Three readings the prose leaves open, declared rather than hidden:

* **clamp before unify** — the clause orders the nodal limit first, so the
  unified series is computed from clamped prices;
* **one substitute value for the replaced set** — the clause says "相关极值的
  替代值", singular, and solving one value for the whole replaced set is what
  makes the mean land exactly on the bound;
* **per-period ratio** — `第一百七十七条（二）` says the replaced periods'
  nodal prices move "同比例", i.e. each period by its own ratio to its own
  unified value; a single day-level ratio would be a different reading.

Degenerate cases the loop must still define, and does:

* a series whose every point is outside the band (or constant) cannot cross it
  by replacement; the substitute step then puts the whole day on the bound
  (`status: all_replaced` / `constant_series`), which is the process's limit;
* a replaced period whose own unified price is zero has no ratio; it stays at
  the clamped value and is listed in `zero_price_periods`. After the 200 floor
  this cannot occur, so the branch is defensive.

Measured: on all ten days the 96-point mean is inside the band, the closest
being 247.9 on 2021-12-21 (13.3 above the floor), so `triggered: false` and the
ratio is 1 everywhere. The trigger, replacement count, hitting value and ratio
are covered by synthetic tests (floor lift 216.7 → 234.6 with a hitting value of
219.56; ceiling cap 566.7 → 547.4 with 784.4). A real-day trigger is
`NOT_TESTED`.

## 4. The unified settlement point price

The rule's object is the generation-side, energy-weighted average of nodal
prices (declared cleared energy day-ahead, actual on-grid energy real-time).
What the settlement layer computes, by decision:

* **generation side only**: the three real-power generators PV21, PV23, WIND30,
  weighted by their cleared output; the reactive-only condensers are excluded
  because they inject no active power;
* **the four grid-side storage units are excluded from numerator and
  denominator** — their status as `发电侧主体` is not established for this
  project, and M3 already recorded that their classification in V2.2 is a load
  or a generator depending on the run's role. This is a **project assumption**,
  declared as such in the module docstring and marked in every report;
* **load side settles at the unified price**, not at its node's price
  (`settle_day_v8`), which is the clause's own reading: the unified settlement
  point price exists to be the load's price;
* **zero-weight periods** fall back to the load-weighted nodal mean, flagged
  `fallback_periods`. On the ten days the fallback count is zero, because PV
  and wind output is positive in every period.

Sensitivity of the exclusion decision, measured as the same ten days with the
fleet counted as generation side (injection = `max(discharge − charge, 0)`,
weighted at its bus): the unified mean moves by at most 0.7 CNY/MWh, and the
limit still never triggers. The decision therefore does not change any
conclusion in this report; it would matter on a day with either much more
storage volume or a mean near a bound.

## 5. What the settlement limits do to the per-unit ledger

Per-unit payoffs, raw duals → settlement prices (CNY/day, ten validation days):

| Day | ESS9 | ESS14 | ESS17 | ESS27 | fleet |
| --- | --- | --- | --- | --- | --- |
| 2021-10-18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2021-11-12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2021-12-04 | −7.7 | −7.2 | −5.0 | −11.8 | −31.7 |
| 2021-12-06 | −28.3 | −25.3 | −20.5 | −34.9 | −109.0 |
| 2021-12-07 | −47.8 | −25.7 | −28.6 | −82.9 | −185.0 |
| 2021-12-08 | −108.5 | −85.5 | −81.4 | −126.1 | −401.4 |
| 2021-12-14 | −39.3 | −13.6 | 0.1 | −65.9 | −118.8 |
| 2021-12-21 | −153.7 | −138.7 | −71.8 | −154.5 | −518.8 |
| 2021-12-25 | −6.5 | −0.6 | −0.5 | −2.8 | −10.4 |
| 2021-12-30 | −57.3 | −50.4 | −29.6 | −56.9 | −194.3 |

Every change is a loss and every change is on the purchase side. A V8 policy
trained against the cleared duals optimizes a different market from the one the
rule settles; whether that difference helps or hurts a *quoting* policy is not
established here and must be re-measured once an environment carries the
settlement layer (`NOT_TESTED`; the environment is out of this round's scope).

## 6. The declaration/execution time structure

The rule's structure, from `第四十一条`–`第四十五条` and `第五十五条`:

| Time | Event |
| --- | --- |
| D-1 09:30 | boundary conditions and the day's declaration/settlement bands published |
| D-1 10:30 | declaration closes; a missing declaration takes the default quote |
| D-1 11:00 | provincial day-ahead pre-clearing |
| D-1 11:30 / 13:30 | interprovincial and East China trades against the pre-clearing result |
| D | the cleared plan executes; storage's charge/discharge plan clears the dispatch safety check before execution (`第五十四条`) |

The training environment's structure:

* 24 blocks of 4 committed periods, each cleared with a 20-period lookahead;
* the quote is re-declared per block from the block's observation;
* the carried SOC links the blocks, so the day is a chain of four-period
  commitments rather than one day-ahead schedule.

Consequences, stated rather than hidden:

1. the "96-point series" the limits are applied to is a concatenation of 24
   cleared windows with possibly different quotes; the rule's object is one
   day-ahead series. This is the closest object the environment has, and it is
   used as a declared approximation;
2. a policy's quote can depend on prices it has already seen that day, which a
   D-1 declaration cannot do with D-day prices. That is not leakage — the
   observation contract is causal — but it is a market the rule does not have;
3. the rule's storage participation is "declare a plan, clear the safety check,
   execute", with no re-bidding; the environment's re-bidding is a modelling
   choice that M7's §5 proposes to revisit.

## 7. The charge-quote monotonicity ambiguity

Recorded here and **not adjudicated**:

* `第五十四条` (body text): "报价曲线必须随出力增加单调非递减" — one sentence,
  one direction, stated for "the quote curve" of a storage unit that declares
  both a charge and a discharge curve.
* `附件六 第六节 说明 3`: "随着出力增加，充电价格曲线应单调非递增，放电价格曲线
  应单调非递减，放电最低报价高于充电最高报价" — two directions, opposite, plus
  the ordering `min(discharge) > max(charge)`.

Read literally, the body text makes the charge curve non-decreasing, which the
annex forbids; read as shorthand for the discharge curve, the body text is
silent on the charge curve. The annex is the declaration form, so it is the one
the clearing should enforce; but the body text is the operative clause, and this
report does not choose between them. What the implementation does in the
meantime:

* the ordering `min(discharge) > max(charge)` is applied to open legs
  (`da_quote_map_v8.quote_curve_legal`, `local_da_settlement_v8.legal_quote_order`);
* the truthful declaration (both legs closed, price 0) is left untouched — it is
  outside the annex's ordering region by construction, so a projection that
  always enforced the ordering would move the baseline;
* the monotonicity direction of each curve is not enforced anywhere, because the
  map emits one segment per leg and the property is vacuous there.

The ambiguity becomes material only if a multi-segment quote is implemented
(M7 §5); until then it changes no number.

## 8. The dynamically published daily bands

`第四十一条（6）` has the operator publish the day's declaration and settlement
price bands as a boundary condition at D-1 09:30; `第一百七十六条` allows both
bands to be adjusted dynamically. `附件 运行参数建议值` items 6–8 give the
initial values this report implements (nodal `200–1500`, secondary
`234.6–547.4`, α = 1.3).

Whether the published band differed from the annex's value on any of the ten
validation days cannot be established here: the repository holds no record of a
published daily band, and the data library pairs 2022 load days with a single
2025 price curve. **BLOCKED** — the risk is that the limits implemented here are
the annex's initial values while the days being measured may have cleared under
a different published band.

## 9. Blocked and not tested

| Item | Status | Reason and risk |
| --- | --- | --- |
| The published daily band for each validation day | BLOCKED | no source in the repository; limits may differ from the annex's |
| A real day that triggers the secondary limit | NOT_TESTED | the ten validation days are inside the band; the replacement path is tested synthetically only |
| The exact step-2 to step-7 formulas of `附件二` | BLOCKED | the V2.2 text extraction lost them (formula placeholders only); the prose loop is implemented and this reading is declared |
| The rule's own charge-curve monotonicity direction | BLOCKED | body text and annex conflict; §7 |
| Whether a quantity below rated capability is a legal declaration | BLOCKED | `附件六 第六节 说明 1` says the last segment's end equals maximum capability; the model treats the quantity leg as available capability. No published Q&A in the repository; the price-refusal path is legal under either reading, so no measured result depends on it. |
| A settlement-priced training environment | NOT_TESTED | out of this round's scope by decision |
| Whether the fleet is a `发电侧主体` for the unified price | NOT_TESTED | classification not established; the exclusion is a declared project assumption with a measured sensitivity of ≤ 0.7 CNY/MWh on the ten days |

## 10. What follows for V8

* The settlement layer is the ledger V8's payoff must be measured on. It is
  post-clearing and does not change any dispatch, so an environment can adopt it
  by changing what `unit_cash` is priced at, not by changing the clearing.
* The floor's measured effect (purchase price 90.7 → 202.6; ten-day fleet
  payoff −464 → −2033) is the same order as the whole V7 delta signal (tens of
  CNY/day). A V8 result measured on raw duals cannot be compared with a
  settlement-based claim.
* The declaration band gap (`0–600` in `window_day` against `1500` in the rule)
  is an environment change, not an action-space one; M6 widens the action space
  to the rule's ceiling and leaves the clearing band where it is, so a v8 policy
  exercising the tail would still be clipped by the clearing until that gap is
  closed.
