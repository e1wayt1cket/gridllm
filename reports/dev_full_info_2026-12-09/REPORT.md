# Full-information storage profit and market normality

Date: 2026-12-09. Diagnostic only: no training, selection or qualification.

Command: `PYTHONPATH=src C:/Users/26036/.conda/envs/energy_env/python.exe tools/dev_full_info_probe.py --grid-dates 2021-06-04,2021-11-05,2022-06-04 --grid-units ESS9`
Artifact: `reports/dev_full_info_2026-12-09/results.json`.

Sample: one certificate-qualified day per month, 14 days across 2021-06..2022-12,
none of the 20 unqualified days. The sample is a magnitude probe, not an annual
estimate.

## Definitions

- **Absent-price bound**: the four units quote zero quantity, the day clears,
  and each unit's own bus LMP is used as an exogenous series. The unit then
  chooses its schedule freely (exact SOC recursion, 100 CNY/MWh on both legs,
  terminal stock valued at the day's last external price). This ignores the
  unit's own price impact; it is an upper bound, not an attainable profit.
- **Truthful-outcome bound**: the same LP on the LMP of the truthful-fleet
  clearing. It includes the fleet's own effect at the truthful dispatch but is
  not a best-response bound.
- **Realised**: the day clears with a constant quote and the unit is paid its
  bus LMP on the settled legs. The raw column uses the clearing's conditional
  LMP (the training ledger); the v8 column applies the rule's settlement
  controls (`nodal_post`: [200,1500] clamp, then the secondary limit).

## Headline (CNY per unit per day)

Medians over the 14 days; means are dominated by the 2022-06-04 scarcity day.

| Quantity | ESS9 | ESS14 | ESS17 | ESS27 |
| --- | ---: | ---: | ---: | ---: |
| Absent-price bound, raw LMP | 159.7 | 160.7 | 161.0 | 161.9 |
| Absent-price bound, v8 settlement | 119.1 | 121.3 | 121.7 | 127.4 |
| Truthful-outcome bound, raw LMP | 23.0 | 20.7 | 19.9 | 26.5 |
| Truthful-outcome bound, v8 settlement | 0 | 0 | 0 | 0 |
| Realised, truthful quote, raw | 2.6 | -8.1 | -12.3 | 13.9 |
| Realised, truthful quote, v8 | -48.4 | -45.7 | -44.4 | -47.8 |
| Realised, fixed 375 quote, raw | 4.8 | 1.0 | 0.3 | 6.0 |
| Realised, fixed 375 quote, v8 | 4.8 | 1.0 | 0.3 | 6.0 |

Fleet (four units) medians: absent-price bound 638/day; truthful-outcome bound
90/day raw and 0/day v8; realised 375 14/day; realised truthful -1/day raw and
-177/day v8. The scarcity day 2022-06-04 reaches 1150-1254/unit raw
(757-838/unit v8), and it alone raises the fleet mean from 14 to 416/day.

The constant-quote grid (ESS9, 3 days) finds at most 7.2/day on a typical day
and 1202/day on the scarcity day. On 2021-06-04 that is essentially the whole
truthful-outcome bound (7.41); on 2021-11-05 it is 6.68 against an absent-price
bound of 133, so the gap is the value of a time-varying, perfectly informed
schedule and of the unit's own price impact, neither of which a constant quote
can capture. On 2021-06-04 the best 7.2 has zero discharge: the unit charges
and banks the energy, which the settlement values at the day's last external
price. That is inventory speculation, not round-trip arbitrage.

## The v8 settlement price floor removes the arbitrage

On 2022-12-14, ESS9 charges when the raw bus LMP is 34.0 CNY/MWh. The v8
settlement floor raises the charge price to 203.6, while the discharge price
stays at 287.0. Per MWh charged the raw margin is about +8 (287 x 0.8464 -
34.0 - 200.7); under the floor it is about -161 (287 x 0.8464 - 203.6 - 200.7),
where 200.7 = 100 x (1/0.92 + 0.92) is the round-trip degradation cost. The
unit's truthful ledger moves from +12 raw to -296 v8 on that day. Across the
sample the truthful quote loses 45/unit/day at the median under v8 prices. The
fixed 375 quote is unchanged on typical days because it barely trades: at 375
the unit does not charge below the floor, so it also earns almost nothing; on
the scarcity day the v8 cap still cuts its take from 1150-1254 to 757-838.

This is a finding about the rule's settlement prices, not a request to change
them. Its consequence for the project is a ledger question: the training
reward uses the raw conditional LMP (`rl_da_env.block_payoffs`), while
`local_da_settlement_v8` pays storage at `nodal_post`. A policy optimising the
raw ledger learns an arbitrage the settlement does not pay.

## Market normality

14/14 sampled days:

| Check | Result |
| --- | --- |
| Exact dispatch optimal | PASS 14/14 |
| Reduced physical audit passed | PASS 14/14 |
| Exact physical audit passed | PASS 14/14 |
| AC replay passed | PASS 14/14 |
| Simultaneous charge/discharge | 0 MW on every day |
| Voltage range | 0.9300 to 1.0646 pu (band 0.93-1.07) |
| Gateway import max | 3.498 MW (limit 3.0 + 1.0 emergency) |
| LMP finite, negative periods | 0 |
| LMP above 1500 | 1 day (2022-06-04, 352 bus-periods) |
| v8 ledger residual | 0.00 on every day (an identity in the module, not an independent check) |

`qualified_for_settlement` is false in this run because the price certificate
was not re-probed (`price_qualification: NOT_TESTED`); the physical and AC
checks are what this probe ran. All 14 days are in the certificate's qualified
set at the truthful quote (`reports/v8/qualification_summary.json`), so the
certificate result is PASS by that record, not by this run.

## Pivotal day

2021-09-02 cannot clear with the fleet absent: peak load 4.012 MW exceeds the
3.0 + 1.0 MW gateway, and the exact model returns infeasible. The fleet is
required for feasibility, so the absent-price bound does not exist and the
price-taker assumption is invalid. The truthful-fleet clearing gives 71-110
CNY/unit that day, bracketed but not a strategic best response.

## Caveats

- The absent-price bound overstates: it ignores the fleet's own price impact
  and the fact that 1.6 MW of storage is a large share of the 1.0 MW emergency
  window. The truthful-outcome LP is a reference, not a bound.
- No bilevel best response was solved. The true full-information strategic
  value lies between the two LP references and the constant-quote grid.
- The grid covers ESS9 only, three days, nine constant quote pairs. It is a
  mechanism probe, not an optimum over time-varying quotes.
- The sample is one day per month. No annual total, no seasonal claim and no
  independent-generalisation claim follows.
- The v8 settlement columns use the settlement module directly; they were not
  re-certified against the rule text here.

## NOT_TESTED

- Price certification of the sampled days in this run (the existing 136-day
  certificate covers them at the truthful quote).
- The unit's strategic best response with its own price impact.
- Actions in the dense box above 600 CNY/MWh: the v8 window (`window_day_v8`)
  accepts the [0,1500] band, and this probe uses it; the older `window_day`
  does not.
