# M9-A++: storage settlement-profit bounds under the clearing tolerance

Date: 2026-11-30. Scope: an independent review round between M9-A+ and M9-B.
The question is whether the paired quote differentials can be certified on
**settlement profit**, not on the clearing objective. No Actor or Critic is
trained, no candidate manifest is created or finalised, and M9-B is not
started. V7 `V7_candidate_009` and V8 `V8_candidate_001` are untouched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Provenance, reproduction and artifacts

`PASS` — a new tool, new outputs, no frozen edit.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src <energy_env python> tools/audit_profit_bounds_m9a_pp.py --pilot --out-dir reports/v8/m9a_plus_plus --seconds 120
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src <energy_env python> tools/audit_profit_bounds_m9a_pp.py --tight --out-dir reports/v8/m9a_plus_plus --seconds 120
```

`reports/v8/m9a_plus_plus/run.log` and `tight_run.log` hold the console output.
The pilot covers 8 states, 12 pairs, 24 arms and 140 solver calls; the tight
run covers 3 certified arms and 15 solver calls.

`PASS` — the pilot's observed gaps reproduce M9-A+. All 12 `(state, agent,
pair)` rows match `reports/v8/m9a_plus/counterfactual_delta_bounds.csv`
exactly: `matched 12/12`, maximum absolute difference `4.44e-16` CNY. The
observed values are therefore the same settlement numbers M9-A+ labelled.

`PASS` — M9-A and M9-A+ are unchanged. Their hashes still match the values
recorded by those rounds:

| Artifact | sha256 |
| --- | --- |
| `reports/v8/m9a/paired_clears.csv` | `6e799efa…aecb9` |
| `reports/v8/m9a/paired_dataset.npz` | `7431e2d5…1dabb` |
| `reports/v8/m9a_plus/strict_certified_distribution.csv` | `f611767e…adff3` |
| `reports/v8/m9a_plus/counterfactual_delta_bounds.csv` | `307fb472…ecb37` |
| `reports/v8/m9a_plus/ESS14_solver_precision_audit.csv` | `8175db7f…dfdb` |
| `reports/v8/m9a_plus/M9A_plus_acceptance.json` | `c14c7bf8…d505` |

New artifacts:

| File | Content | sha256 |
| --- | --- | --- |
| `profit_bounds.csv` | 24 arms: observed payoff, conditional min/max, repriced extrema | `9a34d89d…35ea3` |
| `paired_delta_bounds.csv` | 12 paired intervals, repriced sensitivity, fixed-reference variant and fleet variant | `01af0e52…b6812` |
| `ESS14_certification_review.csv` | all 27 usable ESS14 states; 3 pilot rows, 24 `NOT_RUN_PILOT` | `d030bd16…333e` |
| `solver_cost_summary.csv` | 140 solver calls: status, gap, runtime, feasibility | `eb3f80ff…02ac2` |
| `tight_band.csv` | 3 certified arms at a 1e-4 objective band | `98e29d5e…fb56` |
| `tight_band_solvers.csv` | 15 solver calls behind the tight band | `2e856271…1cf2` |
| `M9A_plus_plus_acceptance.json` | counts, runtimes, tight-band composite, limits | `0db25555…c0b50` |

`profit_bounds.csv` and `ESS14_certification_review.csv` are byte-identical
across the two pilot runs (same hashes). `solver_cost_summary.csv` was
regenerated, so its hash changed and it records this run's solver times;
`paired_delta_bounds.csv` and the acceptance JSON changed because the
fixed-reference columns are new. The helper tests
(`pytest tests/test_m9a_plus_plus_bounds.py tests/test_m9a_plus_audit.py tests/test_m9a_audit.py -q`):
`21 passed`, including the interval classifier at the tie/material boundaries,
the gap sign for both quote legs, the repriced-sensitivity widening and the
fixed-reference interval.

## 1. What settlement profit depends on

`PASS` — the M9 target is `block_payoffs` -> `unit_cash` over the block's four
committed periods. For one unit:

```
profit = sum_t dt * ( price[t, bus] * (discharge[t] - charge[t])
                      - degradation * (charge[t] + discharge[t]) )
```

with `t` in the four committed periods, `dt = 0.25 h`, `degradation = 100
CNY/MWh`, no inventory term and no terminal-SOC term. It depends on:

1. that unit's `charge[t]` and `discharge[t]` in the committed periods;
2. the raw bus LMP `price[t, bus]` in the same periods, which is
   `balance[t, bus].Pi / dt` from the continuous, direction-fixed pricing
   model;
3. `dt` and the degradation rate.

The price at one bus is itself a function of every injection and load in the
network, so the profit depends indirectly on the whole dispatch. It is not a
term of the clearing objective, and the clearing objective is not a payoff.

`INFERRED` — at a fixed price vector the expression is **linear** in the
unit's legs, not quadratic. With the price endogenous it is **bilinear**
(primal dispatch x dual price). It is therefore not a convex quadratic
objective, and it cannot be added to the clearing MIP as one. Treating the
price as a parameter gives the conditional problem solved here; treating it as
a decision variable requires the pricing problem's dual variables and
complementarity conditions in the same model.

`PASS` — the clearing objective gap does not bound profit. The three certified
arms in `tight_band.csv` have an objective gap of exactly `0`, yet their profit
ranges at a 1e-4 objective band are 2.67 to 36.87 CNY wide (Section 5). A
certificate on the objective is not a certificate on the settlement.

## 2. What the existing model can and cannot solve

`PASS` — price-conditional bounds, without changing the clearing rule. For one
arm, the tool builds the existing `ClearingModel(day, exact=True)`, adds

```
clearing_objective <= accepted_objective + GAP_TOLERANCE * |accepted_objective|
```

and replaces the objective with the unit's committed-period profit at that
arm's observed LMP. It solves min and max. The accepted objective, not the
solver bound, is the cap: it is a feasible point at or above the optimum, so
the set contains both the true tolerance band and the rule's bound-relative
acceptance set. The result is a valid interval **conditional on the observed
LMP vector**.

This is implementable because the existing model already exposes the charge
and discharge variables and the pricing solve already returns the bus LMPs.
It changes no primal clearing constraint and no market rule.

`NOT_TESTED` / `BLOCKED` — a market-wide profit bound with the existing model.
It is a different mathematical object:

- The price is not a decision variable of the clearing MIP; it is the dual of
  a separate continuous pricing model solved after the directions are fixed.
- A market-wide bound must minimise/maximise profit over primal dispatches
  **and** over the dual optimal face that prices them. That is a bilevel or
  equilibrium problem (an MPEC), not a MILP.
- A big-M linearisation of the complementarity conditions needs finite bounds
  on every dual variable and one binary per complementarity pair; the pricing
  model also carries the direction pattern. Gurobi has no MPEC interface.
- The dual can be non-unique at a degenerate pricing LP, so even a fixed
  primal dispatch can admit a range of prices; that range is part of the
  uncertainty, not a solver artefact.

The obstruction is mathematical and implementation-level, not a missing
parameter. A market-wide bound would be a new analysis model, even if the
primal clearing rule stayed unchanged.

## 3. Price-conditional bounds on the pilot

`PASS` — 12 paired intervals, all computed with the construction above. The
bound uses the solver's own `ObjBound` as each endpoint, so an unfinished
bound solve widens the interval rather than narrowing it. Runtime uses the
solver clock, not wall time.

| State | Agent | Pair | Observed CNY | Conditional interval CNY | Fixed-reference interval CNY | M9-A+ label | Bound class | Fleet class |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| 2021-07-30\|14 | ESS27 | 325 vs 375 | 3.28 | [-117.97, 121.80] | [-43.53, 67.29] | SMALL_UNCERTAIN | UNCERTAIN_LABEL | NOT_RUN |
| 2021-06-18\|20 | ESS27 | 325 vs 375 | 1.10 | [-100.90, 85.82] | [-65.84, 33.95] | SMALL_UNCERTAIN | UNCERTAIN_LABEL | NOT_RUN |
| 2022-06-21\|20 | ESS14 | 325 vs 375 | -122.43 | [-164.48, 161.51] | [-131.65, 16.43] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | UNCERTAIN_LABEL |
| 2022-10-30\|14 | ESS14 | 325 vs 375 | -76.38 | [-193.86, 191.20] | [-135.20, 52.30] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | NOT_RUN |
| 2021-10-06\|20 | ESS14 | 325 vs 375 | -89.17 | [-180.16, 171.40] | [-141.13, 27.48] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | NOT_RUN |
| 2021-12-24\|14 | ESS9 | 375 vs 484 | -19.50 | [-208.91, 202.04] | [-78.41, 123.72] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | UNCERTAIN_LABEL |
| 2021-12-24\|14 | ESS14 | 375 vs 484 | -21.47 | [-208.94, 200.35] | [-80.41, 120.02] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | UNCERTAIN_LABEL |
| 2021-12-24\|14 | ESS27 | 375 vs 484 | -41.24 | [-163.04, 163.77] | [-100.06, 64.26] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | UNCERTAIN_LABEL |
| 2021-12-24\|17 | ESS14 | 375 vs 484 | -25.97 | [-201.88, 216.32] | [-81.36, 131.43] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | NOT_RUN |
| 2021-12-24\|17 | ESS17 | 375 vs 484 | -54.74 | [-221.61, 243.82] | [-110.57, 130.83] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | NOT_RUN |
| 2021-12-24\|20 | ESS27 | 325 vs 375 | 0.00 | [-75.52, 78.49] | [-26.25, 52.24] | UNCERTAIN_LABEL | UNCERTAIN_LABEL | UNCERTAIN_LABEL |
| 2021-12-24\|20 | ESS27 | 375 vs 484 | -10.24 | [-72.08, 76.17] | [-45.83, 26.90] | MATERIAL_UNCERTAIN | UNCERTAIN_LABEL | UNCERTAIN_LABEL |

Every interval straddles zero; none is inside the 0.1 CNY tie band. The
observed value lies inside its own interval on all 24 arms
(`observed_outside: 0`). The 6 fleet-total pairs that were run also straddle
zero; their widths are 300 CNY or more (`paired_delta_bounds.csv`,
`fleet_gap_lo_cny`/`fleet_gap_hi_cny`). Six pairs have no fleet run and are
marked `NOT_RUN`.

The fixed-reference column holds the reference arm at its observed payoff and
varies only the quote arm (`gap_lo_fixed_ref_cny`/`gap_hi_fixed_ref_cny`). All
12 straddle zero, so the result does not depend on letting the reference arm
move through its own conditional range. The intervals are narrower than the
two-sided ones but still 72.7 to 241.4 CNY wide: the narrowest is
`2021-12-24|20` ESS27 375-vs-484 at `[-45.83, 26.90]` about an observed
`-10.24` CNY, and the `2021-12-24|20` ESS27 325-vs-375 tie (`5.9e-05` CNY
observed) admits `[-26.25, 52.24]` CNY, still far outside the 0.1 CNY tie
band.

Solver evidence (`solver_cost_summary.csv`): 140/140 calls returned
`OPTIMAL` and feasible; 75 of the 92 MIP calls were certified to a 1e-4 gap,
17 have a reported gap above 1e-4, and their intervals use the solver's valid
bound. The other 48 calls are pricing solves with no MIP gap.
Solver time totals 74.2 s, median 0.649 s per call, maximum 6.703 s. This is a
feasibility result: the conditional bound is cheap enough to run at scale,
even though the result it gives is not a certificate.

## 4. Repricing sensitivity

`PASS` — the conditional interval holds the observed price fixed. Each bound
dispatch was re-solved through the pricing model at its own directions, and
its profit recomputed at that own price. Three of the 48 arm extrema move by
more than 1 CNY:

| State | Agent | Quote | Repriced minus conditional CNY | Committed bus price move CNY/MWh |
| --- | --- | --- | ---: | ---: |
| 2021-07-30\|14 | ESS27 | 325 | -1.03 (min extremum) | 60.39 |
| 2021-12-24\|14 | ESS9 | 484 | +41.00 (max extremum) | 108.34 |
| 2021-12-24\|14 | ESS14 | 484 | +40.87 (max extremum) | 108.51 |

The maximum movement is 41.0 CNY, larger than 7 of the 12 observed gaps. This
is the concrete reason a price-conditional endpoint is not a market-consistent
profit: the dispatch that attains the conditional maximum can face a different
LMP when it is priced. Widening each arm's interval by its repriced extrema
(`gap_lo_repriced_cny`, `gap_hi_repriced_cny`) leaves all 12 pair classes
`UNCERTAIN_LABEL`. The uncertainty result therefore does not depend on the
fixed-price simplification; the repricing only makes the intervals wider.

## 5. Tight band around certified awards

`PASS` — three pilot arms have an accepted dispatch certified to 1e-4, so a
1e-4 band around the award is a band around the optimum. Profit still varies
inside it:

| State | Agent | Quote | Observed CNY | Tight profit range CNY | Width CNY |
| --- | --- | --- | ---: | ---: | ---: |
| 2021-12-24\|14 | ESS9 | 484 | 0.00 | [-0.59, 2.08] | 2.67 |
| 2021-12-24\|20 | ESS27 | 325 | 10.24 | [-0.38, 36.49] | 36.87 |
| 2021-12-24\|20 | ESS27 | 484 | 0.00 | [-0.36, 5.32] | 5.68 |

The 484 max in the third row is not certified to 1e-4 (the incumbent is 2.88
and the bound 5.32); the interval uses the bound, so it is valid but loose.

`PASS` — this bears directly on the single `MATERIAL_CONFIRMED` row of
M9-A+. That row is `2021-12-24|20`, ESS27, `325_vs_484 = -10.238480` CNY,
certified because both endpoint arms are optimal and the 375 baseline cancels.
Reconstructing the same composite from the two tight ranges gives

```
484 - 325  in  [-36.85, +5.70] CNY
```

which straddles zero, while the observed composite is `-10.24` CNY. The two
endpoints come from the separate arms' own bands, so this says the two arms'
optimal faces admit a difference of either sign, not that one joint dispatch
reverses it — the 325 and 484 arms are different markets. Within that reading,
the label is true for the two returned optimal dispatches; it is not a
property of the optimal face.

## 6. Priority review

`PASS` — ESS14. The 27 usable 325-vs-375 states are in
`ESS14_certification_review.csv`. Three were run in the pilot; the other 24 are
`NOT_RUN_PILOT`, as the task requires a small feasibility set before any
expansion.

| State | Split | Observed CNY | M9-A+ label | Conditional interval CNY | Bound class |
| --- | --- | ---: | --- | ---: | --- |
| 2021-10-06\|20 | fit | -89.17 | MATERIAL_UNCERTAIN | [-180.16, 171.40] | UNCERTAIN_LABEL |
| 2022-06-21\|20 | fit | -122.43 | MATERIAL_UNCERTAIN | [-164.48, 161.51] | UNCERTAIN_LABEL |
| 2022-10-30\|14 | holdout | -76.38 | MATERIAL_UNCERTAIN | [-193.86, 191.20] | UNCERTAIN_LABEL |

The measured ESS14 direction is still uniformly negative on the full 27-state
set, but the conditional band admits both signs at all three largest gaps. The
direction is `INFERRED`, not certified.

`PASS` — the rare 325-vs-375 positives. Two were run (`2021-07-30|14` ESS27 and
`2021-06-18|20` ESS27); both are `UNCERTAIN_LABEL`. The five positives of
M9-A+ are not certified, and these two do not certify them.

`PASS` — 375-vs-484 material negatives. Four were run (`2021-12-24|14` ESS9,
ESS14, ESS27 and `2021-12-24|17` ESS17); all four conditional intervals
straddle zero. The observed lower-ask order is real in the measured
settlements, but not certified as a direction.

`PASS` — the one certified composite. It is the tight-band result in Section
5: the observed `-10.24` CNY is inside a conditional interval that spans both
signs. This is the strongest single finding of the round.

## 7. Categories

`PASS` — the five required categories over the 12 pilot pairs:

| Category | Rows |
| --- | ---: |
| `ZERO_CONFIRMED` | 0 |
| `SMALL_CONFIRMED` | 0 |
| `MATERIAL_CONFIRMED` | 0 |
| `DIRECTION_CONFIRMED` | 0 |
| `UNCERTAIN_LABEL` | 12 |

No pair is forced into zero or a sign. `DIRECTION_CONFIRMED` would apply to an
interval that stays one-signed but spans a magnitude boundary; none did. The
same table holds after the repriced-sensitivity widening and after the
fixed-reference variant (`bound_class_fixed_ref` is `UNCERTAIN_LABEL` on all
12). The scope column is
`PRICE_CONDITIONAL_ON_OBSERVED_LMP` and `market_wide_certificate` is `false`
on every row, so even a confirmed category in a later run would be a
conditional statement until a market-wide model exists.

The M9-A+ `MATERIAL_CONFIRMED` label is not reproduced here as a market-wide
label. The tight-band composite shows why: the label is a statement about two
returned optimal dispatches, not about all optimal dispatches.

## 8. Deliverables

| File | Role |
| --- | --- |
| `reports/v8/M9A_plus_plus_profit_bound_audit.md` | this report |
| `reports/v8/m9a_plus_plus/profit_bounds.csv` | per-arm observed payoff and conditional bounds |
| `reports/v8/m9a_plus_plus/paired_delta_bounds.csv` | per-pair intervals, repriced sensitivity, fixed-reference and fleet variants |
| `reports/v8/m9a_plus_plus/ESS14_certification_review.csv` | all 27 usable ESS14 states with pilot status |
| `reports/v8/m9a_plus_plus/solver_cost_summary.csv` | every solver call with status, gap, runtime, feasibility |
| `reports/v8/m9a_plus_plus/tight_band.csv` | certified arms at a 1e-4 objective band |
| `reports/v8/m9a_plus_plus/M9A_plus_plus_acceptance.json` | counts, runtimes, tight composite, limits |
| `tools/audit_profit_bounds_m9a_pp.py` | the bound and repricing tool |
| `tests/test_m9a_plus_plus_bounds.py` | helper checks, no Gurobi |

## 9. Preservation of frozen material

`PASS` — this round added `tools/audit_profit_bounds_m9a_pp.py`,
`tests/test_m9a_plus_plus_bounds.py`, `reports/v8/m9a_plus_plus/` and this
report. It edited no M9-A or M9-A+ artifact and no frozen source. V7
`V7_candidate_009`, V8 `V8_candidate_001`, the 375 reference quote, the 10
CNY/day threshold, the clearing rule and the reward scale are unchanged. No
Actor or Critic was trained, no `V8_candidate_002` was created or finalised,
and no M9-B work was started.

## 10. Limits

- `NOT_TESTED` — a market-wide profit bound. Every interval here is
  conditional on one arm's observed LMP. Section 2 states the obstruction.
- `NOT_TESTED` — the remaining 1500 pair measurements. This round is the
  required small feasibility set: 8 states, 12 pairs, 24 arms.
- `NOT_TESTED` — the 24 non-pilot ESS14 states, the 92 other 325-vs-375
  negatives, the other 3 positives and the other 28 of the 32 material
  375-vs-484 negatives.
- `NOT_TESTED` — settlement under the v8 rule (`local_da_settlement_v8.py`),
  which clamps nodal prices to `[200, 1500]`, builds a unified generation-
  weighted series and applies a `[234.6, 547.4]` secondary band. The M9 target
  is the raw-LMP `block_payoffs`; the two are different settlement objects.
- `INFERRED` — the bilinear/MPEC characterisation in Section 2 is a derivation
  from the pricing code (`balance.Pi / dt`), not an experiment.
- The 1% cap is a conservative outer set around the accepted objective. The
  rule's own bound-relative acceptance set is narrower; no certificate exists
  on either set.
- A repriced extremum is a sensitivity point, not a bound over all dispatches:
  only the two extrema of each arm were re-priced.
- An interval straddling zero means the direction is not certified; it is not
  evidence that the true difference is zero or that it changes sign in a
  particular realisation.
- The tight-band composite joins two arms' separate bands. It bounds the two
  arms' separate uncertainties, not the uncertainty of one joint dispatch,
  because the 325 and 484 arms are different market runs.
- One measurement run per setting; Gurobi's own `ObjBound` is used, so a
  non-certified extremum is a valid but loose endpoint.

## 11. Consequence for the review

The clearing MIP certifies the **clearing objective**, and M9-A+ correctly
said it cannot certify settlement profit from that gap. This round adds the
measurement of what the gap does allow:

1. Price-conditional profit intervals exist and are cheap (140 solves in 74.2
   solver-seconds), but all 12 pilot pairs' conditional intervals straddle
   zero at the frozen 1% acceptance tolerance.
2. Even a certified 1e-4 optimum does not pin the settlement: the certified
   ESS27 325 arm ranges over 36.9 CNY, and the tight-band interval for the one
   M9-A+ `MATERIAL_CONFIRMED` composite admits both signs.
3. A market-wide certificate needs an MPEC over the pricing dual; that model
   does not exist and was not built.

So the M9 labels are measured settlements of particular accepted dispatches,
not properties of the clearing optimum. For M9-B the choice is a review
decision: fit on the measured labels with their uncertainty recorded, or first
change the protocol to select a unique dispatch (or price), or build the MPEC
bound. None is taken here.

M9-A++ ends here. M9-B is not started; no Actor or Critic is trained; no
`V8_candidate_002` is created or finalised; V7 and V8 candidate sets remain
frozen and unmodified.
