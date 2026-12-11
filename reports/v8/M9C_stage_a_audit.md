# M9-C Stage A Audit

Date: 2026-12-01. Scope: `PRICE_CONDITIONAL_ON_OBSERVED_LMP`.
Execution basis: `reports/v8/M9C_stage_a_execution_note.md`.
Stage A stops here for human review. Stage B is not started.

## Verdict summary

| Item | Verdict | Evidence |
| --- | --- | --- |
| Cap v2 admits the rule's candidate on all three sign branches | PASS | `branch_tests.json`: three feasibility solves, all `OPTIMAL`, all candidates feasible |
| Each cap path keeps the candidate inside its own boundary | PASS | `branch_tests.json` path rows: 9 of 9 `award_inside = true`; Test C uses `cap_rel`/`cap_abs` per path |
| Cap v2 changes no certified label relative to cap v1 | PASS | `cap_comparison.csv`: 12 of 12 pairs `UNCERTAIN_LABEL` under both caps |
| Endpoint bounds valid and certified | PASS | 96 of 96 bound solves `OPTIMAL`, max gap `4.708e-05`; 12 of 12 pairs certified under the v2 arms |
| Observed difference reproduced | PASS | `observed_reproduction.csv`: 12 rows, max absolute difference `0.0` CNY |
| MATERIAL cuts under both caps | PASS (measurement) | `acceptance.json`: `material_v1 = 0`, `material_v2 = 0` |
| Fixed-dispatch price stress isolated | PASS at `seed1`; FAIL for `barrier_homogeneous` | `price_stress_a.csv`: 8 states isolated at `seed1`; dispatch changed on 8 of 8 `barrier_homogeneous` runs |
| No drift at the tested setting | PASS | max primal difference `6.86e-09`, max LMP difference `6.45e-07` CNY/MWh |
| Dual uniqueness | NOT_TESTED | No uniqueness test exists; no-drift is not evidence of uniqueness |
| Full reclear outcome sensitivity | PASS (none observed) | `reclear_b.csv`: 0 of 8 states sensitive; max payoff difference `0.003996` CNY |
| Frozen trees unchanged | PASS | `frozen_hashes_before.json` and `frozen_hashes_after.json` are byte-identical (`cmp`), 46 files |
| Import side effects | PASS (clean) | `import_side_effects.json`: `clean = true`, 0 events |
| Formal MATERIAL coverage | BLOCKED | The time-basis clarification record for formal threshold use does not exist |

## 1. What was run

Tool: `tools/audit_m9c_stage_a.py`. Output:
`reports/v8/m9c_stage_a/`. Python 3, Gurobi and gurobipy 13.0.1, single-threaded
OMP/MKL. The tool hashed the five frozen trees before and after the run.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src /c/Users/26036/.conda/envs/energy_env/python.exe tools/audit_m9c_stage_a.py --out-dir reports/v8/m9c_stage_a
```

Unit tests: `tests/test_m9c_stage_a.py`, 3 passed in 0.20 s.

The run covers 8 pilot states and 12 quote pairs: 6 pairs on 325 vs 375 and 6
pairs on 375 vs 484, split `fit` (10 pairs) and `holdout` (2 pairs).

## 2. Cap v1 vs cap v2

`cap_comparison.csv`, 12 rows.

- Every pair is `UNCERTAIN_LABEL` under cap v1 and under cap v2. The certified
  intervals all contain zero; none has a confirmed sign at the pilot.
- The v2 interval is at least as wide as the v1 interval on all 12 pairs. The
  per-endpoint signed cap difference `cap_v2 - cap_v1` is in
  `[0.2716, 0.5959]` CNY across the 24 endpoints. The width increase is
  `0.17`-`0.81` % and changes no class.
- For `a0 < 0` cap v2 is tighter than cap v1 (for example, `a0 = -5`:
  `cap_v1 = -4.95`, `cap_v2 = -4.9505`), which is why the signed difference is
  recorded instead of a dominance assertion.

No MATERIAL label exists under either cap in this pilot, so cap v2 cannot be
rejected here on label change. Its acceptance rests on the constructive branch
tests in Section 4, not on this pilot's labels.

## 3. Observed-difference reproduction

`observed_reproduction.csv`: 12 rows compare the Stage A observed payoff at the
off-quote arm with the M9-A++ record. `reproduction_max_abs_diff_cny = 0.0` on
all 12 rows. The Stage A clear is the same accepted dispatch and the same
`block_payoffs` ledger, so the reproduced observed differences are identical,
not merely close.

Note that one row is an observed tie: `2021-12-24|20` ESS27 325 vs 375 has an
observed signed gap of `5.93e-05` CNY, inside the `0.1` CNY tie band. Its
certified interval still spans zero.

## 4. Branch tests

`branch_tests.json`.

- Feasibility: positive (`a0 = 5`, candidate `5.0405`), negative (`a0 = -5`,
  candidate `-4.9605`) and zero (`a0 = 0`, candidate `0.0005`) each solve to
  `OPTIMAL` under cap v2. 3 of 3 feasible.
- Path boundaries: on the 9-point grid, every path row keeps the award inside
  the cap. The zero row is the only row where the relative path has no value;
  the absolute path gives `cap_v2 = 0.001`. For `a0 = ±0.05` the absolute path
  is the binding one; for `|a0| >= 1` the relative path is.
- Test A is the accepted-clear comparison: the solver bound, the incumbent and
  the cap are taken from the same clearing model and objective, and the
  incumbent satisfies `b_v <= a0 <= cap`.

Zero-objective runtime audit (`zero_branch_probe.json`, Gurobi 13.0.1):

- constant zero objective: `OPTIMAL`, `ObjVal = 0`, `ObjBound = 0`, gap `0`.
- zero incumbent with nonzero bound (`ObjBound = -10`): status reports
  `OPTIMAL` while the relative gap is infinite.

This is why the zero branch is written on the incumbent and the cap, not on a
bound: a zero-objective acceptance path in `clear_window` reads
`dispatch["optimal"]` and does not reclassify a zero incumbent.

## 5. Endpoint validity and certification

`solver_cost_summary.csv`.

- 96 bound solves, composed as 48 per cap version (12 pairs x 2 arms
  (reference, quote) x 2 ends (min, max)) x 2 cap versions: 96 `OPTIMAL`,
  96 `certified`, maximum MIP gap `4.708e-05`, below `CERTIFIED_GAP = 1e-4`.
- 24 quote-arm clears: 24 `OPTIMAL`.
- `endpoints_valid = 12`, `endpoints_certified = 12` in `acceptance.json`
  (pair-level count on the v2 arms). The v1 endpoints are certified by the
  same bound rows; 48 of 48 v1 bound solves are certified.

## 6. MATERIAL cuts

`acceptance.json`: `material_v1 = 0`, `material_v2 = 0`.

Both cuts are reported. In this pilot no pair-certified interval lies wholly
beyond the 10 CNY/block threshold in either direction, so there is no MATERIAL
row to carry into a later stage. This is a coverage fact about the 12 pilot
pairs, not evidence that no MATERIAL difference exists in the full state set.

The time-basis clarification record for formal threshold use is absent. Per the
v2.2 ruling, these cuts are reference-only; they are not formal MATERIAL
coverage.

## 7. Experiment A: fixed-dispatch price stress

`price_stress_a.csv`, 8 states x 3 settings. Full primal vectors were compared;
`price_reading = "Pi"` on every row.

- `seed1`: dispatch consistent on all 8 states. Maximum primal difference
  `6.86e-09` (tolerance `1e-6`); maximum LMP difference `6.45e-07` CNY/MWh
  (tolerance `1e-6`). All 8 are `NO_DRIFT_AT_TESTED_SETTING`. The largest P2
  price transmission is `1.57e-09` CNY, far below the `0.1` CNY block
  tolerance.
- `barrier_homogeneous`: dispatch changed on all 8 states. Maximum primal
  difference `4.27e-04`; LMP moved by up to `7.13e-03` CNY/MWh. All 8 are
  `NOT_ISOLATED_DISPATCH_CHANGED`; no price difference from this setting is
  used or attributed to dual non-uniqueness.

Counts: `price_settings_isolated = 16`, `price_settings_not_isolated = 8`,
`price_unstable_states = 0`. The isolated count includes the eight `default`
reference rows and the eight `seed1` rows.

What this establishes: at the default and `Seed = 1` settings, the accepted
pricing LP reproduced the same dispatch and the same LMP to numerical
tolerance. What it does not establish: that the dual is unique. No-drift at two
settings is not a uniqueness proof, and none is claimed.

## 8. Experiment B: fixed-quote full reclear

`reclear_b.csv`, 8 states x 2 settings (default, `seed1`).

- 0 of 8 states are `reclear_outcome_sensitive`.
- Maximum primal difference `6.86e-09`; maximum LMP difference `6.45e-07`
  CNY/MWh; maximum per-unit payoff difference `0.003996` CNY (state
  `2021-12-24|17`), all below their respective thresholds.

This is an outcome-sensitivity result only. It is not evidence of dual
uniqueness and is not combined with Experiment A into a uniqueness claim.

## 9. Solve cost and runtime

`solver_cost_summary.csv`: 168 solve rows.

| Kind | Rows |
| --- | --- |
| reference clear | 8 |
| quote clear | 24 |
| cap v1 bounds | 48 |
| cap v2 bounds | 48 |
| pricing LP (3 settings x 8) | 24 |
| full reclear (2 settings x 8) | 16 |

Solver time summed over rows: `74.96` s. Wall time of the run: `93.72` s.
Maximum single solve: `3.91` s.

## 10. Frozen state and import side effects

- `frozen_hashes_before.json` and `frozen_hashes_after.json` are byte-identical
  (`cmp`), covering 46 files under the five frozen trees: M9-A, M9-A+, M9-A++,
  `formal_training_v7`, `formal_training_v8`.
- The tool would have exited nonzero if the hashes had differed. That failure
  path was not exercised in this run; the equality is the positive evidence.
- `import_side_effects.json`: `clean = true`, 0 write-mode opens, mkdirs,
  renames or removes; subprocess return code 0.
- V7 `V7_candidate_009`, V8 `V8_candidate_001`, the 375 reference, the 10
  CNY/block floor and the M9-A/M9-A+/M9-A++ artifacts are unchanged.

## 11. Not established

- **Dual uniqueness: NOT_TESTED.** Neither experiment is a uniqueness test.
- **Shaped-reward hinge equivalence: NOT_TESTED.** Stage A measures the
  unshaped P2 difference; the trained `per_block` term is C2-shaped and divided
  by 100.
- **Formal MATERIAL coverage: BLOCKED.** The threshold's time-basis
  clarification record does not exist, so the MATERIAL cuts are reference-only.
- **MATERIAL existence over the full state set: NOT_TESTED.** Only 8 pilot
  states and 12 pairs were audited.
- **Other solver settings: NOT_TESTED.** `Method = 2` with `BarHomogeneous = 1`
  was tested and is not isolated; no other setting family was probed.
- **Failure-path behaviour of the frozen-hash guard: NOT_TESTED.** The guard
  did not fire.

## 12. Stop state

Stage A is complete and stops for human review. Not started or changed: M9-B,
actor and critic training, V8 `Candidate_002` finalization, any frozen
manifest, any clearing rule.
