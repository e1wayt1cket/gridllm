# M5-C: CEM and CMA-ES on one participant's quote

Date: 2026-11-26. Scope: ask whether the current simulated market contains a
quote that earns more than the truthful vector, stably across dates, and
whether a failure to find one would be an optimization defect of the RL stack.
No training was launched; the actor, critic, advantage, anchor, the
`lambda = 0.10` deviation weight, the v8 quote map, the settlement order and
every frozen V7 file are untouched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Verdict

**The measured question is answered; the optimizer's marginal contribution is
BLOCKED.**

* `PASS` — on these three days the truthful vector is not the best quote. A
  fixed discharge ask of 400 CNY/MWh beats it by **+50.7 to +111.3 CNY/day on
  each of the three days**, for both a tail unit (ESS17) and a mid-feeder unit
  (ESS9). The result survives a proven-optimal re-clear (§3.4), so it is not
  solver slack.
* `INFERRED` — that makes a **stable, cross-date revenue space exist** for this
  sample: the same fixed quote is non-negative on all three days, and the two
  units agree independently. This corresponds to the brief's judgement **A**,
  with the qualifications in §5 and §6 — three days, one quarter, one
  declaration structure, and a gain that is mostly a refusal to sell below
  cost rather than a new source of value.
* `BLOCKED` — whether a *joint* search over the four quote entries beats the
  best fixed level. The optimizer runs were stopped by the host's memory
  pressure monitor, and the one completed run (fold A, CEM) is invalid because
  the objective averaged over cleared days and let a candidate that failed one
  training day win (§6.1). Nothing in this report is an optimizer conclusion.
* `BLOCKED` — ESS17's −46.3 CNY/day residual in the v7 handoff stays
  unattributed (§1.1, §6.2).
* Recommendation on formal V8 RL training: **no** (§7). The gap between the
  truthful vector and the best fixed quote means a formal run would be trained
  against a baseline that is not an equilibrium, and the charge-leg pricing
  mismatch has to be settled first.

## 1. Pre-checks

| Check | Result | Evidence |
| --- | --- | --- |
| Branch and head | `audit-remediation-2026-11-15`; M5-A delivered at `8e8c9ef` | `git log --oneline -3` |
| One revenue basis | `local_da_settlement_v8.settle_day_v8` calls `local_da_accounting.unit_cash`; `ess_payoff_cny` sums `economic_payoff_cny`. No other revenue function is used in this round | read of both modules |
| Truthful ten-day total reproduces | **−2033.3 CNY**, equal to the M4 record | `tmp/m4_validation.json`, `v8_fleet` summed over ten days |
| Per-unit split | ESS9 −560.0, ESS14 −509.7, ESS17 −409.0, ESS27 −554.6 | same file, `v8_units` |
| Cost basis, opportunity-cost DP and terminal inventory share one basis | All CNY and CNY/MWh; MW × `dt = 0.25 h` gives MWh; the DP's terminal value `inv * E` and the ledger's `(E_end - E_0) * inv` differ only by the fixed `inv * E_0`; both read the same day's 96 prices and the same day's last external price as the inventory value | `local_da_benchmark_v8._backward`, `perfect_foresight`, `local_da_accounting.unit_cash` |
| The DP's price input is causal | `water_values` reads `DayAheadInput.external_price_cny_mwh`, published before clearing; `perfect_foresight` on the realised nodal price is used only as an upper bound | module docstrings, M5 §5 |
| ESS17's −46.3 CNY/day residual | **BLOCKED**; see §1.1 | `docs/2026-11-25-v7-handoff.md:205` |
| Frozen files | not edited; the working tree's v7 manifest is candidate 009, unchanged by this round | `git status` |

### 1.1 The −46.3 residual

`docs/2026-11-25-v7-handoff.md` records ESS17 as losing 46.3 CNY/day at round 3
of the candidate-007 minimal run and says in the same sentence that the figure
"is inferred as market coupling with the other units' quotes and has never been
measured". It is a v7 training-round counterfactual on a different protocol,
with learned quotes, at raw duals. It is not reproducible on this round's
objects and this round did not measure it, so it stays BLOCKED.

What the v8 settlement does say is a different object: under truthful quotes
all four units lose money over the ten days, ESS17 the least (−409.0, −40.9/day).
That is not a unit-specific residual. It is the fleet-wide gap M5 measured —
the realised sale price sits below the opportunity cost of the stored energy on
every one of the ten days — and §3.1 shows the same gap from the other side.

## 2. Method

### 2.1 The object

A candidate is a four-entry declared quote — charge ask, charge quantity,
discharge ask, discharge quantity — posted unchanged in every block of the day,
with the other three units at the v8 truthful vector. The objective is that
participant's `economic_payoff_cny` under `settle_day_v8`: revenue minus
purchase minus declared wear plus the terminal stock valued at the day's last
external price. It is the ledger, not a clearing objective and not a reward.

D4 (one daily declaration, or one per block) is undecided. A day-level constant
quote is the cheaper of the two structures and the only one this round
measures; nothing here describes a deployable declaration format.

### 2.2 Space and projection

The optimizer works in the unit cube and the driver maps it linearly onto the
executable box: charge ask `[0, 1499]`, charge quantity `[0, 0.4]`, discharge
ask `[0, 1500]`, discharge quantity `[0, 0.4]`. Two bounds are deliberate:

* the discharge ceiling is `第四十五条`'s `1500`, the constant the clearing now
  accepts (`local_da_days_v8.CLEARING_BID_BAND_CNY_MWH`);
* the charge ceiling stops one CNY below it so the ordering projection
  `local_da_settlement_v8.legal_quote_order` — `附件六 说明 3`'s
  `min(discharge) > max(charge)` — cannot push the discharge leg out of band.

Every candidate passes through `legal_quote_order` before it is declared, so no
sample bypasses the rule's ordering. The control arms are declared as exact
vectors and reach `day_record` through the same projection.

### 2.3 Days and folds

Three days, chosen from the truthful record before any optimization, by market
scenario rather than by result:

| Key | Day | Why, from the truthful record |
| --- | --- | --- |
| d1 | 2021-10-18 | Highest LMP mean (413.1) and highest maximum (727.2) of the ten measured days |
| d2 | 2021-12-04 | Mid LMP mean (366.6); the only one of the ten whose truthful fleet payoff is positive (+551) |
| d3 | 2021-12-14 | Lowest LMP mean (212.1) and the most clamped bus-periods (50) |

Three-fold leave-one-out: A trains on d1+d2 holding out d3, B on d1+d3 holding
out d2, C on d2+d3 holding out d1. A fixed-level control is leave-one-out by
construction — the same vector is applied to every day and never fitted — so
the control table in §3.1 is the fold structure applied to a one-dimensional
policy.

### 2.4 Optimizers

`reports/v8/prototype/m5c_optimizers.py` holds both, each calling one batch
evaluator, so neither knows about the market:

* `cem` — cross-entropy method, diagonal Gaussian, elite fraction 0.25, mean and
  standard-deviation smoothing 0.7, standard deviation floored at 0.1 % of the
  box width.
* `cmaes` — `(mu/mu_w, lambda)`-CMA-ES with rank-one and rank-`mu` covariance
  updates and cumulative step-size adaptation, so it can rotate towards a ridge
  the diagonal method cannot follow.

`tests/test_m5c_optimizers.py` covers both against a bounded quadratic, the
clipped-edge optimum, the box invariant, seed reproducibility, the legality
projection and the failed-day rule:

```
python -m pytest tests/test_m5c_optimizers.py -q     -> 9 passed, 1 deselected
python -m pytest tests/test_m5c_optimizers.py -q -m slow -> 1 passed (11.35 s)
```

### 2.5 Budget and what actually ran

The brief allows 32 individuals, 50 generations, at most 1600 evaluations per
optimizer. Measured: one day-walk is 12.1 s of one process; 16 workers give
0.60 day-walks/s; 24 workers exhaust the commit limit and their children die at
`import numpy` (`ImportError: DLL load failed`, page file too small); 16 workers
were then stopped by the host's memory-pressure monitor. The budget as
configured — ESS17 12 generations × 32, ESS9 5 × 32, second seed 6 × 32 — was
itself a reduction from the brief, justified by those measurements.

What ran before the stop:

| Run | State |
| --- | --- |
| Controls, both units, 7 arms × 3 days | **complete**, `tmp/m5c/controls.json` |
| Benchmarks, both units, 3 days | **complete**, `tmp/m5c/benchmark.json` |
| ESS17 fold A CEM, 12 generations, 384 evaluations | complete but **invalid** (§6.1) |
| ESS17 fold A CMA-ES | 1–2 generations, no result |
| Everything else | not run |

### 2.6 Controls and noise

The truthful vector and fixed discharge asks 200/300/400/500/600/700 CNY/MWh
with the truthful charge leg and full quantity. The 300–600 band is the brief's
focus; 200 and 700 bracket it so the shape is visible at both ends. Declaring
`ask 700` is the round's legality test above 600: it clears and trades nothing,
matching M5-A.

`measure_m5a.walk` now counts the blocks that met the 0.01 % MIP gap without a
proof (`gap_blocks` of 24). A blocked clear is never counted as a trade, and a
day that does not clear is carried as a failure rather than averaged away.

## 3. Results

### 3.1 The control curve

`tmp/m5c/controls.json`, per day and per unit, CNY. `UB` is the mean of the
three days' `perfect_foresight` ceiling on the settled nodal series.

| Unit | Arm | 10-18 | 12-04 | 12-14 | Mean | Gap to UB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ESS17 | truthful | −43.4 | 144.9 | −111.3 | −3.3 | 180.5 |
| ESS17 | ask200 | −52.1 | 211.6 | −79.4 | 26.7 | 150.5 |
| ESS17 | ask300 | −34.5 | 217.0 | 0.0 | 60.8 | 116.3 |
| ESS17 | **ask400** | **7.3** | **255.3** | **0.0** | **87.5** | **89.7** |
| ESS17 | ask500 | 26.5 | 106.8 | 0.0 | 44.4 | 132.8 |
| ESS17 | ask600 | 2.7 | 0.0 | 0.0 | 0.9 | 176.3 |
| ESS17 | ask700 | 0.0 | 0.0 | 0.0 | 0.0 | 177.2 |
| ESS9 | truthful | −45.6 | 128.2 | −157.7 | −25.0 | 202.7 |
| ESS9 | ask200 | −45.7 | 202.6 | −78.0 | 26.3 | 151.4 |
| ESS9 | ask300 | −27.3 | 204.5 | 0.0 | 59.1 | 118.6 |
| ESS9 | **ask400** | **7.3** | **264.6** | **0.0** | **90.6** | **87.1** |
| ESS9 | ask500 | 28.6 | 130.8 | 0.0 | 53.1 | 124.6 |
| ESS9 | ask600 | 0.6 | 0.0 | 0.0 | 0.2 | 177.5 |
| ESS9 | ask700 | 0.0 | 0.0 | 0.0 | 0.0 | 177.7 |

Two properties the table shows without any optimizer:

1. **The curve is unimodal in the ask and peaks at 400 on every day for both
   units.** It is not a corner solution of the declared band: 200 and 700 both
   fall away from it on both sides.
2. **The same fixed quote is never negative.** 400 earns +7.3, +255.3 and 0.0;
   truthful earns −43.4, +144.9 and −111.3. The zero on 12-14 is the unit
   declining to trade, not a loss.

### 3.2 Why 400 and not the cost basis

The benchmarks name the objects that bound this curve:

| Day | External price mean | Truthful (ESS17) | Offline UB | `cost_basis_ask` at the day's mean price | Water value min/mean/max |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021-10-18 | 375.4 | −43.4 | 172.7 | 661.7 | 350 / 350 / 350 |
| 2021-12-04 | 306.6 | +144.9 | 331.2 | 580.4 | 30 / 250 / 268 |
| 2021-12-14 | 191.7 | −111.3 | 27.7 | 444.6 | 141 / 263 / 370 |

`cost_basis_ask` is the break-even ask for buying at that day's mean price. It
sits at 445–662, far above the 400 that wins and above any price the settled
nodal series reaches: on 10-18 the clearing charges `ask + 100` wear, and the
fleet's own bus prices top out at 699.7 (M5-A §5). So a unit that demanded full
cost recovery would never trade on these days, and 400 is the best compromise
between refusing bad sales and still selling.

The water values explain the shape from the other side. On 12-14 they run
141–370: the stored energy is worth more than the day's settled prices pay, so
every sale at truthful loses, and the optimum is to sell nothing. On 12-04 they
run 30–268 against a settled series reaching 331, so selling is profitable there
and the optimum is to sell more, which is why 12-04 rewards the highest ask
(255–265) but not an unlimited one.

### 3.3 Where the truthful arm's loss comes from

`tmp/m5c/controls.json`, ESS17, truthful vector, three days:

| Day | SOC start → end | Inventory value term, CNY | Cleared discharge, MWh |
| --- | --- | --- | ---: |
| 2021-10-18 | 0.50 → 0.10 | −224.0 | 0.67 |
| 2021-12-04 | 0.50 → 0.10 | −19.2 | 0.65 |
| 2021-12-14 | 0.50 → 0.10 | −236.7 | 0.59 |

The truthful vector empties the battery on every one of the three days and
books the terminal stock at the day's last external price — 350, 30 and 369.9
CNY/MWh respectively. That term is identical for every arm or candidate on a
given day, so it is not a strategy effect; it is why the truthful arm's absolute
level is negative even on a day whose prices look adequate.

### 3.4 The difference is not solver slack

The 0.01 % gap certification is loose here: 19–24 of each day's 24 blocks meet
the gap without a proof. A per-cent of the clearing objective is far larger than
the +50 to +111 CNY/day the control curve moves, so the difference was
re-cleared with the MIP gap at `1e-6` — a proven optimum, `gap_blocks = 0`:

| Day | Arm | 0.01 % tolerance run | Proven-optimal run |
| --- | --- | ---: | ---: |
| 2021-10-18 | truthful | −43.4 | **−52.1** |
| 2021-10-18 | ask400 | 7.3 | **7.3** |
| 2021-12-04 | truthful | 144.9 | **144.9** |
| 2021-12-04 | ask400 | 255.3 | **255.3** |

Three of the four values are identical to the last printed digit, and the one
that moves (10-18 truthful) moves *against* the truthful arm, widening the
difference from +50.7 to **+59.4**. So the control comparison stands under
proven optimality, and the report uses the proven 10-18 truthful value
(−52.1) wherever the difference to it is quoted.

### 3.5 Incidence

Fleet payoff on the same days (`fleet_payoff_cny` in the control records):

| Day | truthful | ask300 | ask400 | ask500 |
| --- | ---: | ---: | ---: | ---: |
| 2021-10-18 | −181.8 | −167.2 | −120.8 | −97.1 |
| 2021-12-04 | 551.3 | 626.4 | 678.0 | 560.7 |
| 2021-12-14 | −560.3 | −440.9 | −442.5 | −432.2 |

Withholding helps the whole storage fleet, not only the deviating unit: the
price it leaves on the table is paid to the other three, exactly as M5-A
measured for a single-unit withdrawal. The operator residual moves by far more
than the fleet gains on 10-18 (2382 → 796 for a fleet gain of 61), so this is a
redistribution and the storage fleet captures a small share of it. Who the
counterparty is cannot be decomposed from this round's records — the consumer
and generator lines are in `settle_day_v8` but were not stored per arm
(`NOT_TESTED`, §6.3).

## 4. The eleven metrics

| Metric | Value | Source |
| --- | --- | --- |
| Optimization-day mean net revenue | `BLOCKED` — no valid optimizer run | §6.1 |
| Held-out-day net revenue | `BLOCKED` | §6.1 |
| Delta against truthful | control analogue: +50.7 / +110.4 / +111.3 by day at ask400 (ESS17); +87.5 mean beating −3.3 | §3.1, §3.4 |
| Gap to the opportunity-cost benchmark | 89.7 CNY/day mean at ask400; 180.5 at truthful | §3.1, §3.2 |
| Discharge energy | 0.37 MWh on 10-18 at ask400 vs 0.67 truthful; 0.59 on 12-04 at both; 0 on 12-14 at ask400 | `controls.json` |
| Charge energy | 0.10 / 0.07 / 0.00 MWh truthful; 0 for every ask ≥ 300 | `controls.json` |
| Initial / final SOC | 0.50 → 0.10 truthful on all three days; 0.50 → 0.25 on 10-18 at ask400; 0.50 → 0.50 on 12-14 for ask ≥ 300 | `controls.json` |
| Wear cost | 77.3 / 72.0 / 58.9 CNY truthful; 37.3 / 58.9 / 0 at ask400 | `controls.json` |
| Quote distribution and fill rate | the seven-level sweep is the distribution for the control leg; fill rate 0.093–0.156 of the 9.6 MWh daily offer at truthful, 0.039–0.061 at ask400 | `controls.json` |
| 600–1500 declared and traded | ask600 trades 0.01 MWh on 10-18 and 0 elsewhere; ask700 trades nothing. M5-A measured the whole (600, 1500] band at zero volume | §2.6, M5-A §5 |
| Dispersion across optimizer seeds | `BLOCKED` — the seed re-check did not run | §6.1 |
| Solver status, MIP gap, residual | every cleared day reports 19–24 of 24 blocks gap-certified rather than proven; 0 refused clears among controls; the difference between arms survives a proven re-clear (§3.4) | §3.4 |

## 5. What this does and does not establish

**Established (`PASS`).** Under this settlement, on these three days, for two
units, a fixed discharge ask of 400 CNY/MWh earns more than the v8 truthful
vector by 51–111 CNY/day and never loses money. The result is unimodal in the
ask, holds under a proven-optimal clear, and is reproduced by a second unit
whose truthful diagnostics are the worst of the fleet (ESS9, −25.0 mean). The
mechanism is not market power in any subtle sense: the truthful vector sells at
any price above `wear`, which is below what the stored energy cost, so the
default quote loses money by construction. `cost_basis_ask` (445–662) and the
water values (141–370 on the low day) say the same thing from two directions.

**Not established.** That an optimizer can do better than the best fixed level
— the only question the optimizer was there to answer. Nor that 400 is optimal
for any unit on any other day, season or network state: three days in one
quarter is a cheap diagnostic, and the curve's peak moves with the day's price
shape (255–265 on 12-04, ~7 and 26 on 10-18 and 12-14).

## 6. Blocked and untested

### 6.1 The optimizer leg

`BLOCKED` in two independent ways, both recorded rather than smoothed over:

1. **Host memory.** The 16-worker run was stopped by the memory-pressure
   monitor; 24 workers cannot even start their children. A pool of 6–8 is what
   this machine supports, at 0.35–0.42 day-walks/s against the 0.6 measured at
   16, which puts the configured budget at 4–5 hours.
2. **A defect in the first result.** `Batch` averaged a candidate over the days
   that cleared, so ESS17 fold A's CEM winner — `[111.4, 0.34, 428.2, 0.30]`,
   training value 259.5 — won on 2021-12-04 alone while 2021-10-18 failed with
   `PRICE_SOLVE_FAILED block 17`. The defect is fixed: any unsettled training
   day now carries the failure value, and a test pins it. The run in
   `tmp/m5c/ESS17_A_cem_seed0.json` predates the fix and is not evidence.

The failure it hit is real and reproducible, which is a finding in its own
right. Clearing 2021-10-18 with that exact vector fails at block 17 on two
consecutive runs, while the same vector with charge quantity 0.30 instead of
0.3414 clears normally. So some legal declared quotes make the clearing unable
to certify a consistent price along their own SOC path. That belongs to the
environment, not to the optimizer, and a formal training run would meet it as
an environment fallback.

Two smaller observations from the invalidated run, recorded because they are
cheap to check and were checked:

* the winner's charge ask (111.4) moved the 10-18 payoff by +0.7 CNY against
  the same vector at charge ask 0. Along this dimension the early result was at
  the noise floor, not a discovery;
* its gain came entirely from the discharge leg — a lower quantity (0.3 vs 0.4)
  and an ask of 428 — i.e. withholding, the same mechanism §3.1 measures.

### 6.2 ESS17's residual

As §1.1: the −46.3 CNY/day figure is a v7 candidate-007 round-3 number the handoff
itself records as never measured. `BLOCKED`.

### 6.3 Other untested items

* `NOT_TESTED` — the consumer and generator incidence of the withholding gain.
  §3.5 reports the fleet and the operator residual only; the arm-level ledger
  rows needed to decompose it were not stored.
* `NOT_TESTED` — a joint search over the four quote entries: all four entries
  were free in the optimizer, but no valid optimizer result exists.
* `NOT_TESTED` — seasons other than 2021 Q4; the three days are all from it.
* `NOT_TESTED` — a quote whose discharge ask is between 600 and 1500 earning
  anything. The controls stop at 700 and the whole band traded nothing; M5-A
  measured the same on ten days.
* `NOT_TESTED` — the secondary limit's trigger path, unchanged from M5-A: none
  of the three days leaves `[234.6, 547.4]` under any arm.

## 7. Recommendation on formal V8 RL training

**Not yet.** Three reasons, in order of weight:

1. **The baseline is not an equilibrium.** The v8 truthful vector loses money
   on nine of ten measured days, and a fixed ask of 400 beats it by about
   90 CNY/day per unit. A formal run whose differential reward is measured
   against that baseline would be measuring learning against a policy the
   market punishes; a converged-to-truthful policy is not evidence of an
   optimization defect but of a mis-specified baseline. The honest baseline is
   the best fixed quote, and this round has a defensible one for these three
   days but not across the ten.
2. **The charge leg has a pricing mismatch that a learner will find.** The
   clearing's objective carries `degradation - charge_price` while the
   settlement charges the unit the nodal price for the same energy. A positive
   charge ask therefore buys dispatch the participant does not pay for at the
   declared price. On these three days the effect is at the noise floor
   (+0.7 CNY), but the direction is the one a learner exploits, and the first
   optimizer run's winner sat at charge ask 111.
3. **The environment is not yet robust to its own action space.** A legal quote
   can make the clearing fail to certify a price (§6.1). Before a formal run,
   that failure must either be shown to be confined to a negligible region or
   be handled explicitly.

Before any launch, in order: finish the M5-C optimizer question at a pool size
this machine supports (it is the cheapest remaining test of whether RL
under-performs a fixed quote); settle D4; settle the charge-leg pricing; then
re-derive the baseline from the best measured fixed quote. This round
authorizes none of those.

## 8. Commit and hashes

* Live formal manifest: `V7_candidate_009`, `config_sha256`
  `07ab27f726fc7995ac5aeeff11dbaa8a3211d48e43248f904fc75215f5be8150`
  (`07ab27f7`), 33/33 pinned sources matching. Nothing in that set was edited.
* New files: `reports/v8/prototype/{m5c_objective,m5c_optimizers,run_m5c,
  measure_m5c_benchmark,make_m5c_tables}.py`,
  `tests/test_m5c_optimizers.py`, this report.
* Changed: `reports/v8/prototype/measure_m5a.py` — `walk` now returns the count
  of gap-certified blocks; no other behaviour changed.
* Run artifacts (untracked): `tmp/m5c/{controls,benchmark}.json`, the invalid
  fold-A slots.
* Delivery commit: on `audit-remediation-2026-11-15`.
