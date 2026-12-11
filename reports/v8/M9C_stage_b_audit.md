# M9-C Stage B Execution Audit

Date: 2026-12-01. Scope: `PRICE_CONDITIONAL_ON_OBSERVED_LMP`.
Execution basis: `reports/v8/M9C_stage_b_application.md`.
Threshold basis: `reports/v8/M9C_threshold_time_basis.md`.
Stage B is complete and stops here for human review. M9-B is not started.

This report is a formal execution report, not a design. Every value below is
read from `reports/v8/m9c_stage_b/`; the command and environment are recorded
in `run_manifest.json`.

## Verdict summary

| Item | Verdict | Evidence |
| --- | --- | --- |
| Input pins, 126 states, 1,008 pairs | PASS | `run_manifest.json` input hashes; `state_inventory.csv` 126 rows; `pair_bounds.csv` 1,008 rows |
| Baseline clears | PASS | `state_inventory.csv`: 126 of 126 `baseline_status = 2`; 0 failures |
| Valid-bound admission | PASS | `coverage.json` `all.valid = 1008`, `pairs_no_valid_bound = 0`; threshold 908 |
| Main 1,008-denominator four-class coverage | PASS (measurement) | `coverage.json` `main_denominator_1008`: MATERIAL 0, DIRECTION 0, ZERO 8, UNIDENTIFIABLE 1,000, no-valid 0 |
| Certified admission | PASS (measurement) | `coverage.json` `all.certified = 828`; `valid_uncertified = 180` |
| Five-way labels preserved | PASS (measurement) | `pair_bounds.csv` `label_five`; 8 `ZERO_CONFIRMED`, 1,000 `UNCERTAIN_LABEL` |
| Split isolation | PASS | `coverage.json` `by_split`: 672 fit / 112 select / 224 holdout; `date_split.json` flags |
| Observed-payoff reproduction | PASS | `coverage.json` `reproduction`: 1,512 rows, max absolute difference `0.0` CNY, 0 drift rows |
| Auxiliary gap-column comparison | FAIL (units mismatch) | `pair_bounds.csv` `gap_repro_diff_cny` nonzero on 183 rows: CNY gap compared with the CSV's reward-unit gap column; after `x100` the residual is `1.4e-14` CNY. Does not enter any class |
| Fixed-dispatch price stress A | PASS (measurement) | `price_stress.csv`: 211 isolated settings, 167 not isolated, 1 price drift, 0 unstable states |
| Fixed-quote reclear B | PASS (measurement) | `reclear.csv`: 43 of 126 states sensitive; max payoff difference `0.003996` CNY |
| Solve ledger | PASS | `coverage.json` `solve_ledger.complete = true`; 4,788 of 4,788 solves |
| Frozen trees unchanged | PASS | `frozen_hashes_before.json` and `frozen_hashes_after.json` byte-identical (`cmp`), 58 files |
| Import side effects | PASS | `import_side_effects.json`: `clean = true`, 0 events |
| ZERO labels certified to 1e-4 | NOT_TESTED (none certified) | 8 `ZERO_CONFIRMED` rows have `endpoints_certified = False`; certified denominator ZERO count 0 |
| Dual uniqueness | NOT_TESTED | No uniqueness test; no-drift at a tested setting is not a proof |
| Hinge equivalence to the shaped reward | NOT_TESTED | The audited object is unshaped P2; the training hinge is on the C2-shaped reward |
| Quote-arm repricing endpoints | NOT_TESTED_OR_FAILED | A and B ran on the all-375 baseline context only; every pair row records this status |
| 325 vs 484 derived pair | NOT_TESTED (excluded) | Not in the 1,008 denominator by the approved application |
| Test and holiday blocks | PASS (not used) | `date_split.json` flags; split lists contain only fit, select and holdout dates |

## 1. What was run

Tool: `tools/audit_m9c_stage_b.py`, sha256
`e3be542ac68eb2399c122304aa3f4dcfd996195e35688736b6b8a715e3fb7d60`.
Output: `reports/v8/m9c_stage_b/`. Python 3.10.20, Gurobi 13.0.1 and gurobipy
13.0.1, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`.
The manifest command is:

```
tools/audit_m9c_stage_b.py --out-dir reports/v8/m9c_stage_b
```

run with `C:/Users/26036/.conda/envs/energy_env/python.exe` and `PYTHONPATH=src`.

Unit tests: `tests/test_m9c_stage_b.py`, 7 passed. A one-state smoke run was
executed before the formal run; its output is not part of this report.

Inputs are the frozen M9-A paired dataset:

| Input | sha256 |
| --- | --- |
| `reports/v8/m9a/paired_clears.csv` | `6e799efa35778c150aed9d7ce633ec64f2f2f56061431f1446f51761d12aecb9` |
| `reports/v8/m9a/date_split.json` | `f8b5266e896dbf808ade4a4a4e1e5718789b335c9422461820eedb7f74ecf435` |

The run covered 126 of 126 states, 18 of 18 dates and 1,008 of 1,008
off-reference pairs. Split: 12 fit days / 84 states / 672 pairs, 2 select days
/ 14 states / 112 pairs, 4 holdout days / 28 states / 224 pairs. The derived
325-vs-484 comparison is excluded from the denominator.

Pre-run gates passed: each state has 12 rows, the four SOC values are identical
across those rows, the split column equals `date_split.json`, every source row
has its four pairing flags true, and `load_pair(date)["price_date"]` equals the
CSV price date for every state. No validation, test or holiday date is present.

## 2. Main coverage on the full 1,008 denominator

All 1,008 pairs have valid bounds; `pairs_no_valid_bound = 0` and
`UNCLASSIFIED_NOT_ATTEMPTED = 0`. The main denominator and the valid-bound
denominator therefore coincide.

| Four-class view | Count | Fraction of 1,008 |
| --- | --- | --- |
| MATERIAL | 0 | 0.0 |
| DIRECTION | 0 | 0.0 |
| ZERO | 8 | 0.0079365 (0.79%) |
| UNIDENTIFIABLE | 1,000 | 0.9920635 (99.21%) |
| UNCLASSIFIED_NO_VALID_BOUND | 0 | 0.0 |
| UNCLASSIFIED_NOT_ATTEMPTED | 0 | 0.0 |

Five-way labels on the valid admission: `MATERIAL_CONFIRMED` 0,
`DIRECTION_CONFIRMED` 0, `SMALL_CONFIRMED` 0, `ZERO_CONFIRMED` 8,
`UNCERTAIN_LABEL` 1,000. No `SMALL_CONFIRMED` row exists, so the one-sided
condition for rolling it into DIRECTION is recorded as satisfied but was not
exercised (`small_rollup_check.count = 0`).

## 3. Valid bound versus certified bound

| Admission | Pairs | MATERIAL | DIRECTION | ZERO | UNIDENTIFIABLE |
| --- | --- | --- | --- | --- | --- |
| Valid bound | 1,008 | 0 | 0 | 8 | 1,000 |
| Certified to `1e-4` | 828 | 0 | 0 | 0 | 828 |

The 180 valid-uncertified pairs are 8 ZERO rows and 172 UNIDENTIFIABLE rows.

The 8 ZERO rows are all in state `2021-12-24|2` (fit, block 2), four agents,
both pair types. Their observed gap is exactly `0.0` CNY. Their valid interval
is `[-0.03415, +0.03415]` CNY or narrower, so the true conditional gap is
bounded inside the `0.1` CNY tie band. None of the eight bound pairs is
certified to `1e-4`; the certified denominator therefore contains no ZERO.

Per the application, ZERO is a claim about an interval inside the tie band. The
eight rows satisfy that claim on valid dual bounds, not on a `1e-4` tightness
certificate. They are reported as valid-bound zeros, never as certified zeros.
A certified reading of the full state set contains 828 pairs, all
UNIDENTIFIABLE.

## 4. Stratification

### 4.1 Split

| Split | Pairs | ZERO | UNIDENTIFIABLE | MATERIAL | DIRECTION | Certified | Valid uncertified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fit | 672 | 8 | 664 | 0 | 0 | 574 | 98 |
| select | 112 | 0 | 112 | 0 | 0 | 86 | 26 |
| holdout | 224 | 0 | 224 | 0 | 0 | 168 | 56 |
| pooled | 1,008 | 8 | 1,000 | 0 | 0 | 828 | 180 |

The holdout and select splits contain no identified pair. The only identified
state is in fit. The split was fixed before the run and was not used to choose
a parameter, threshold or reporting cut.

### 4.2 Agent

| Agent | Pairs | ZERO | UNIDENTIFIABLE | Certified | Valid uncertified |
| --- | --- | --- | --- | --- | --- |
| ESS9 | 252 | 2 | 250 | 205 | 47 |
| ESS14 | 252 | 2 | 250 | 207 | 45 |
| ESS17 | 252 | 2 | 250 | 206 | 46 |
| ESS27 | 252 | 2 | 250 | 210 | 42 |

### 4.3 Adjacent quote pair

| Pair | Pairs | ZERO | UNIDENTIFIABLE | Certified | Valid uncertified |
| --- | --- | --- | --- | --- | --- |
| 325 vs 375 | 504 | 4 | 500 | 421 | 83 |
| 375 vs 484 | 504 | 4 | 500 | 407 | 97 |

### 4.4 Block

| Block | Pairs | ZERO | UNIDENTIFIABLE | Certified | Valid uncertified |
| --- | --- | --- | --- | --- | --- |
| 2 | 144 | 8 | 136 | 64 | 80 |
| 5 | 144 | 0 | 144 | 77 | 67 |
| 8 | 144 | 0 | 144 | 117 | 27 |
| 11 | 144 | 0 | 144 | 138 | 6 |
| 14 | 144 | 0 | 144 | 144 | 0 |
| 17 | 144 | 0 | 144 | 144 | 0 |
| 20 | 144 | 0 | 144 | 144 | 0 |

### 4.5 Independent states and dates

| Class | States | Dates |
| --- | --- | --- |
| MATERIAL | 0 | 0 |
| DIRECTION | 0 | 0 |
| ZERO | 1 | 1 |
| UNIDENTIFIABLE | 125 | 18 |

The 1,000 UNIDENTIFIABLE pairs come from 125 states; the remaining state is the
single ZERO state. Every state and every date contributes at least one pair.
The per-split state counts are 84 fit, 14 select and 28 holdout; date counts are
12, 2 and 4.

## 5. Observed gaps and interval widths

The observed signed gap is descriptive. It is not a class and is never
substituted for the conditional interval.

All 1,008 pairs: 730 observed zeros, 226 negative and 52 positive. 833
observed gaps lie inside the `0.1` CNY tie; 99 have absolute value above
`10.0` CNY. The range is `-131.2143` to `17.4883` CNY.

| Pair | Zero | Negative | Positive | Absolute above 10 CNY |
| --- | --- | --- | --- | --- |
| 325 vs 375 | 344 | 127 | 33 | 64 |
| 375 vs 484 | 386 | 99 | 19 | 35 |

| Agent | Zero | Negative | Positive | Absolute above 10 CNY |
| --- | --- | --- | --- | --- |
| ESS9 | 182 | 54 | 16 | 25 |
| ESS14 | 180 | 59 | 13 | 28 |
| ESS17 | 179 | 63 | 10 | 27 |
| ESS27 | 189 | 50 | 13 | 19 |

Valid conditional interval widths on all 1,008 pairs: minimum `0.0681` CNY
(the eight ZERO rows), median `124.7645` CNY, 90th percentile `324.0385` CNY,
maximum `466.5858` CNY. The 1,000 UNIDENTIFIABLE intervals all contain zero;
their widths are minimum `1.6340` CNY, median `125.9755` CNY, 90th percentile
`324.5082` CNY, maximum `466.5858` CNY. Certified intervals: 828 rows, minimum
`9.1739` CNY, median `156.1552` CNY, 90th percentile `335.5521` CNY, maximum
`466.5858` CNY.

The 99 observed differences above `10.0` CNY are not certified to a sign: every
one of their conditional intervals contains zero. The observed magnitude and the
conditional class answer different questions.

## 6. Direction distribution

Among classified MATERIAL and DIRECTION rows the positive and negative counts
are both zero, because neither class exists. The observed sign distribution in
Section 5 is not a classified direction distribution.

## 7. Unidentified reasons

`coverage.json` `unidentified`:

- Count: 1,000 of 1,008 valid pairs.
- `spans_zero`: 1,000 of 1,000.
- Width: minimum `1.6340` CNY, median `125.9755` CNY, 90th percentile
  `324.5082` CNY, maximum `466.5858` CNY.

`pairs_no_valid_bound` is 0, so there is no invalid-bound or missing-state
bucket in this run. The reason every unidentified pair is unidentified is the
same: the near-optimal set admitted by the cap v2 envelope yields a
price-conditional profit interval that contains zero. No pair is relabelled
from its observed gap.

## 8. Experiment A: fixed-dispatch price stress

`price_stress.csv`, 126 baseline contexts x 3 settings = 378 rows. Every row
reads `Pi` on the balance constraint and divides by `dt`. Dispatch is compared
over the full primal vector at `1e-6`; prices at `1e-6` CNY/MWh.

| Setting | Rows | Isolated | Not isolated | Price drift | Max primal difference | Max isolated LMP difference (CNY/MWh) | Max LMP, all rows (CNY/MWh) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default | 126 | 126 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| seed1 | 126 | 85 | 41 | 1 | `6.9790e-04` | `9.1727e-05` | `3.8343e-03` |
| barrier_homogeneous | 126 | 0 | 126 | 0 | `4.1406e-03` | not isolated | `7.7006e-03` |
| total | 378 | 211 | 167 | 1 | `4.1406e-03` | `9.1727e-05` | `7.7006e-03` |

`seed1` statuses: 84 `NO_DRIFT_AT_TESTED_SETTING`, 41
`NOT_ISOLATED_DISPATCH_CHANGED`, 1 `PRICE_DRIFT_OBSERVED`. The price-drift row
is `2021-10-06|2`: dispatch consistent (`7.81e-08`), LMP difference
`9.1727e-05` CNY/MWh, P2 transmission `0.0`. `barrier_homogeneous` changes the
dispatch on all 126 states.

`price_unstable_states = 0`: among isolated rows the largest P2 price
transmission is `1.5699e-09` CNY, far below the `0.1` CNY block tolerance. The
larger LMP differences in non-isolated rows (`3.8343e-03` at `seed1`,
`7.7006e-03` at `barrier_homogeneous`) and the larger P2 transmission
(`9.9803e-05` at `barrier_homogeneous`) are not price readings: their dispatch
differs, so no LMP change is attributable to a dual change.

What this establishes: at the default setting the pricing LP reproduces the
accepted dispatch and LMP; at `seed1` it does so on 84 of 126 states, changes
the dispatch on 41 and moves the LMP above tolerance on one more; at
`barrier_homogeneous` it does not isolate a price change at all. What it does
not establish: dual uniqueness. No price difference from a non-isolated setting
is attributed to a pure dual change.

The price stress runs on the all-375 baseline context only. No quote-arm
repricing endpoint is tested. Every pair row records
`endpoint_repricing_status = NOT_TESTED_OR_FAILED` with that reason; no pair
carries a repricing no-flip result inferred from the baseline.

## 9. Experiment B: fixed-quote full reclear

`reclear.csv`, 126 contexts x 2 settings = 252 rows. The full chain is clear,
`choose_directions(..., idle_direction=0)`, pricing and `block_payoffs`.

- `default`: 126 `BASELINE`.
- `seed1`: 83 `NO_OUTCOME_DRIFT_AT_TESTED_SETTING`, 43
  `RECLEAR_OUTCOME_SENSITIVE`.
- 43 of 126 states are sensitive.
- Maximum primal difference `6.9790e-04`; maximum LMP difference `0.010881`
  CNY/MWh; maximum per-unit payoff difference `0.003996` CNY.
- The largest payoff movement is below the `0.1` CNY tie. The sensitivity flag
  arises from the primal or LMP differences, not from a payoff flip.

This is an outcome-sensitivity result only. It is not a dual-uniqueness result,
it does not change any pair's class, and it is not combined with Experiment A.

## 10. Reproduction

`coverage.json` `reproduction`: 1,512 rows, composed of 504 baseline payoff
rows (126 states x 4 agents) and 1,008 quote payoff rows. Maximum absolute
difference from the M9-A record is `0.0` CNY; `drift_rows = 0`. The payoff
reproduction is exact, not merely within tolerance.

One auxiliary column does not reproduce by construction. `pair_bounds.csv`
`gap_repro_diff_cny` compares the recomputed gap in CNY with the M9-A CSV's
`gap_*` column, which is stored in reward units (`target` units, divided by
100). It is nonzero on 183 rows and `repro_ok` is false for those rows.
Multiplying the stored column by 100 leaves a maximum residual of `1.4e-14`
CNY over all 1,008 pairs and no row above `1e-6`. The mismatch is a unit
conversion in the auxiliary comparison, not a data difference; it does not
enter the interval, the class, the coverage counts or the stop decision. The
report discloses it instead of relabelling the rows after the single formal
run.

## 11. Solve ledger and runtime

| Kind | Expected | Actual |
| --- | --- | --- |
| Baseline clear | 126 | 126 |
| Quote clear | 1,008 | 1,008 |
| Reference-arm bounds | 1,008 | 1,008 |
| Quote-arm bounds | 2,016 | 2,016 |
| Pricing LP | 378 | 378 |
| Full reclear | 252 | 252 |
| Total | 4,788 | 4,788 |

All 4,788 solves return `OPTIMAL`. All 3,024 bound solves are valid; 2,714 are
certified to `1e-4`; 310 have a MIP gap above `1e-4` and 12 above `1e-2`. The
maximum bound gap is `0.027595` (2.76%). Maximum single-solve time is `10.094`
s. Solver time summed over rows is `2,296.38` s; wall time is `3,048.31` s
(50.8 minutes). The ledger `complete` flag is true.

## 12. Frozen state and import side effects

`frozen_hashes_before.json` and `frozen_hashes_after.json` are byte-identical
(`cmp`), covering 58 files under the M9-A, M9-A+, M9-A++, Stage A,
`formal_training_v7` and `formal_training_v8` trees. The tool would have exited
nonzero on a difference; the failure path did not fire.

`import_side_effects.json`: `clean = true`, 0 write-mode opens, mkdirs, renames
or removes; subprocess return code 0.

Not modified: V7 `V7_candidate_009`, V8 `V8_candidate_001`, the 375 reference,
the `10` CNY/block diagnostic threshold, the `0.1` CNY/block tie, the clearing
rules, the M9-A / M9-A+ / M9-A++ artifacts and the Stage A artifacts.

## 13. Threshold and scope statements

- `10` CNY per block is a project diagnostic threshold, not a Jiangsu market
  rule, a regulatory threshold or a bid floor. One block is 1.0 committed hour
  (`4` periods x `0.25` h). See `reports/v8/M9C_threshold_time_basis.md`.
- The audited object is unshaped, block-level settlement net cashflow P2, with
  no inventory term. It is not the C2-shaped training reward.
- The result is `PRICE_CONDITIONAL_ON_OBSERVED_LMP`. It is not a
  payoff-confidence claim, a market-wide certificate, or a claim about states
  outside the 126 fixed states.
- Zero MATERIAL and zero DIRECTION is a measurement on these states under the
  cap v2 near-optimal set. It is not evidence that no true material difference
  exists.

## 14. What is established

1. Every one of the 1,008 pairs has a valid conditional interval; none lacks a
   valid bound, and 828 are certified to `1e-4`.
2. On the fixed 1,008 denominator, the valid-bound classifier returns 8 ZERO
   and 1,000 UNIDENTIFIABLE, with no MATERIAL and no DIRECTION. The certified
   view returns 0 ZERO and 828 UNIDENTIFIABLE.
3. The eight ZERO pairs are one fit state, `2021-12-24|2`, across all four
   agents and both adjacent pairs. Their valid interval is within
   `[-0.03415, +0.03415]` CNY; none is certified to `1e-4`.
4. The select and holdout splits contain no identified pair. The only
   identified state is in fit; no split was used to select a parameter or cut.
5. Ninety-nine observed gaps exceed `10` CNY, but every conditional interval
   for them contains zero. Observed magnitude does not identify a sign.
6. The fixed-dispatch price test is isolated at the default setting on all 126
   states, at `seed1` on 85, and not isolated at `barrier_homogeneous` on any.
   One `seed1` state has dispatch-consistent LMP drift with zero P2
   transmission. No state has P2 price transmission above `0.1` CNY.
7. The fixed-quote reclear moves the primal or LMP on 43 states, with a maximum
   payoff movement of `0.003996` CNY, below the `0.1` CNY tie.
8. The solve ledger closes exactly at 4,788, the frozen trees are unchanged,
   and the import probe is clean.

## 15. Not established

- **Dual uniqueness: NOT_TESTED.** No-drift at the tested settings is not a
  uniqueness proof.
- **Certified ZERO: NOT_TESTED (none).** All eight ZERO labels are valid-bound
  only; the certified denominator has no ZERO.
- **Shaped-reward hinge equivalence: NOT_TESTED.** The diagnostic threshold and
  the training hinge act on different objects.
- **Quote-arm repricing endpoints: NOT_TESTED_OR_FAILED.** A and B ran on the
  all-375 baseline context only.
- **325 vs 484: NOT_TESTED.** Excluded from the 1,008 denominator by the
  approved application.
- **Other solver settings: NOT_TESTED.** Only the three Stage A settings were
  repeated.
- **Failure-path behaviour of the frozen-hash guard: NOT_TESTED.** The guard
  did not fire.
- **Auxiliary gap-column comparison: FAIL (units mismatch).** The
  `gap_repro_diff_cny` comparison is nonzero on 183 rows because it compares a
  CNY gap with the CSV's reward-unit column; after `x100` the residual is
  `1.4e-14` CNY. It does not affect any class or count.
- **States outside the 126, and any market-wide generalisation: NOT_TESTED.**
  The result is conditional on the fixed state set and the observed LMP.

## 16. Stop state

Stage B is complete and stops for human review. Not started or changed: M9-B,
actor and critic training, V8 `Candidate_002` finalization, any frozen manifest,
any clearing rule, the 375 reference, the `10` CNY/block threshold and the
`0.1` CNY/block tie. The eight ZERO labels are not certified zeros; the report
does not promote them.
