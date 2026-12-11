# M9-A+: solver-precision audit of the paired quote differentials

Date: 2026-11-30. Scope: the 1512 quote-pair measurements behind
`reports/v8/M9A_paired_dataset_audit.md` (18 days x 7 blocks x 4 ESS units,
quotes 325 / 375 / 484), split by whether the solver certified each arm to
1e-4. No critic is fitted, no training is authorised, no candidate manifest is
created or finalised. V7 `V7_candidate_009` and V8 `V8_candidate_001` are
untouched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Provenance, reproduction and artifacts

`PASS` — measurement run. The 18-day probe completed all 18 days with
`failures=0` (18 such lines in `reports/v8/m9a_plus/failed_run_partial/run.log`),
producing 126 states, 1134 solves and 1512 pair rows. The aggregation then
raised `KeyError: 'class_target_primary'`: the arm-row builder omitted the
target class, so the classifier downstream had no key to count. The three CSVs
had already been written and are preserved byte-for-byte in
`failed_run_partial/`.

`PASS` — CSV-only finalisation. The builder was fixed and a
`--finalize-from-csv` path added; it rebuilds the 1512 arm rows from the three
per-agent pair rows, cross-checks that the 375 payoff agrees between
`325_vs_375` and `375_vs_484` and that `325_vs_484` equals the two end arms,
then aggregates. No clear is run on this path.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src <energy_env python> tools/audit_solver_precision_m9a_plus.py --finalize-from-csv --out-dir reports/v8/m9a_plus
```

Exit 0; `M9A_plus_acceptance.json` written. A second full solve was started
before this path existed and was stopped by the host for memory pressure after
two days; it wrote no artifact and is not used. The single measurement run
below is the one preserved in `failed_run_partial/`.

`PASS` — reproduction against M9-A. All 1512 reconstructed targets equal the
M9-A `paired_clears.csv` values: `compared_rows: 1512`, `missing_keys: 0`,
`target_mismatches_gt_1e9: 0`, `max_abs_target_difference: 0.0`
(`M9A_plus_acceptance.json.reproduction`). M9-A is unchanged:
`paired_clears.csv` sha256
`6e799efa35778c150aed9d7ce633ec64f2f2f56061431f1446f51761d12aecb9` and
`paired_dataset.npz` sha256
`7431e2d5c1e81bbc5be220eb1d1f6c0083cc631580f6cc6c0645fada2151dabb` still
match its manifest.

| File | Content | sha256 |
| --- | --- | --- |
| `strict_certified_distribution.csv` | 117 certified arms, 17 columns, class column filled | `f611767ef7e87deb365205368170d1635bc0e8e7df1a8175f7609761ac2adff3` |
| `counterfactual_delta_bounds.csv` | 1512 pair rows, 32 columns | `307fb472d9d4a080fedc98931ab3d1cfcf32c8019a5b19d175d5668dbbfecb37` |
| `ESS14_solver_precision_audit.csv` | 27 usable ESS14 325-vs-375 states | `8175db7f679a2df76df4ccfa18cc133f369d460d008f33db8cf7b4a9a980dfdb` |
| `M9A_plus_acceptance.json` | summary, labels, bounds status, provenance | `c14c7bf8407ec57c520826bc171f7a7a6cbd66213459e99c4f7c4bebc7e5d505` |
| `failed_run_partial/strict_certified_distribution.csv` | the original 117 rows with the class column blank | `2cbe8c5d8b50e80a16b39ee3d0a26bf9bbea7ff49b6e2706e754a22619742dce` |

The finalised strict CSV carries the same 117 `(state, agent, quote)` keys as
the original, in a different row order; its measured fields are unchanged and
only the class column was filled. The bounds and ESS14 CSVs were not rewritten.

Helper tests (`pytest tests/test_m9a_plus_audit.py -q -p no:cacheprovider`):
`8 passed`, covering the label layers, band margin, both quote legs of the
375 attachment, target-class propagation, and CSV reconstruction with its
cross-pair consistency check.

One naming caveat: in this project `gap_solved=False` means the dispatch was
**certified to 1e-4**; `gap_solved=True` means it was accepted on the relaxed
path with optimality gap up to `GAP_TOLERANCE = 0.01`. The CSV column records
the solver's own flag, so the certified arms are the `False` rows.

## 1. Five-class distribution of the 117 certified arms

`PASS` — the 117 arms whose dispatch optimality the solver certified to 1e-4.
They are 28 base arms (7 states x 4 agents) and 89 counterfactual arms (48 at
325, 41 at 484). The 28 base arms have target zero by construction.

| Class | All 117 | Off-reference 89 |
| --- | --- | --- |
| EXACT_ZERO | 105 | 77 |
| SMALL_POSITIVE | 1 | 1 |
| SMALL_NEGATIVE | 4 | 4 |
| MATERIAL_POSITIVE | 3 | 3 |
| MATERIAL_NEGATIVE | 4 | 4 |

By agent (Z / SP / SN / MP / MN):

| Agent | EXACT_ZERO | SMALL_POS | SMALL_NEG | MAT_POS | MAT_NEG |
| --- | --- | --- | --- | --- | --- |
| ESS9 | 25 | 0 | 1 | 1 | 2 |
| ESS14 | 26 | 0 | 1 | 0 | 0 |
| ESS17 | 25 | 1 | 2 | 2 | 1 |
| ESS27 | 29 | 0 | 0 | 0 | 1 |

By split (fit 81 / select 23 / holdout 13): fit is 73 Z / 3 SN / 2 MP / 3 MN;
select 19 Z / 1 SP / 1 SN / 1 MP / 1 MN; holdout 13 Z. Of the 89 counterfactual
arms, 23 have a non-zero target; 11 of those are below 0.1 CNY and stay
`EXACT_ZERO`, so 12 carry a material or small class.

The seven states with a certified base arm are `2021-07-30|8`,
`2021-10-14|2`, `2021-10-22|8`, `2021-11-29|11`, `2021-12-24|8`,
`2022-09-02|5`, `2022-12-14|5`. Fifty-five states contain at least one
certified arm of any quote.

`PASS` with a layer caveat — an arm being certified says its own dispatch is
optimal to 1e-4. A target is a difference from the 375 payoff, so the target is
certified only when the 375 arm is certified too. Of the 89 certified
counterfactual arms, only 11 sit in a certified pair with 375, and all 11 are
zero. None of the 12 certified arms with a material or small class has a
certified 375 baseline. Those 12 classes are arm-level statements, not
pair-level ones.

## 2. Solver bounds and the payoff-difference interval

`PASS` — every measurement carries the solver's incumbent and best bound:
`objective_gap_recorded: true` for 1512/1512 pair rows. The derived quantities
are recorded per arm (`clearing_objective_cny`, `objective_bound_cny`,
`absolute_objective_gap_cny = max(0, objective - bound)`) and per pair
(`pair_objective_gap_cny`, the sum of the two absolute gaps).

- Certified arms: 117, all with an absolute objective gap of exactly 0.
- Relaxed arms: 1395. Over their 2790 pair-side occurrences the relative
  optimality gap has median `7.844e-3`, p90 `9.609e-3`, max `9.991e-3`.
- Pair objective gap: 18 pairs at exactly 0 (the certified pairs); median
  `30.77` CNY, p90 `81.64`, p99 `114.76`, max `119.51`.

`NOT_TESTED` / `NOT_DERIVABLE` — a counterfactual payoff-difference interval.
The task asks for an error interval on the payoff difference where the solver
supports one. It does not. The clearing objective is generation, storage and
network cost; participant payoff is the settlement of the returned dispatch at
conditional bus LMPs (`local_da_accounting.unit_cash`), which is not a term of
that objective. An objective bound therefore bounds the wrong quantity. Every
one of the 1512 rows records `payoff_delta_lower_cny` and
`payoff_delta_upper_cny` empty with
`interval_status = NOT_DERIVABLE_FROM_MIP_BOUNDS`. No interval is fabricated.

What certification does buy: if both arms of a pair are certified, each
returned dispatch is optimal to 1e-4 relative gap, so the measured gap is the
difference of two optimal dispatches' settlements. That is stronger than a
relaxed measurement but still not a bound on every optimal dispatch: if the
clearing has multiple optima with different settlements, a certified pair can
report one realisation. Bounding the settlement over the optimal face would
require a second optimisation per arm (maximise/minimise the agent's
settlement subject to the objective staying within its certified band); that is
`NOT_TESTED` and was not run.

## 3. Material differences: confirmed versus uncertain

`PASS` — of 191 material pair differences, 1 is `MATERIAL_CONFIRMED` and 190
are `MATERIAL_UNCERTAIN`.

| Pair | Material rows | Confirmed | Uncertain |
| --- | --- | --- | --- |
| 325 vs 375 | 64 | 0 | 64 |
| 375 vs 484 | 35 | 0 | 35 |
| 325 vs 484 | 92 | 1 | 91 |

The confirmed case is `2021-12-24` block 20 (fit), ESS27, `325_vs_484`,
`gap_cny = -10.238480`: 484 pays 10.24 CNY more than 325. Both the 325 and 484
arms are certified with an absolute objective gap of 0. The 375 arm at that
state is relaxed, so the two component pairs are not certified:
`325_vs_375` is `+0.000059` CNY (a measured tie, `UNCERTAIN_LABEL`) and
`375_vs_484` is `-10.238539` CNY (`MATERIAL_UNCERTAIN`). The composite gap is
certified because the 375 baseline cancels between its two arms; the component
gap is not, because one of its arms is not certified.

Of the 190 uncertain material rows, 170 have both arms relaxed and 20 have
exactly one certified arm; none has both.

## 4. Layered trust of the labels

`PASS` — the six labels over all 1512 pair rows, with the solver state behind
each:

| Label | Rows | Both arms relaxed | One certified | Both certified |
| --- | --- | --- | --- | --- |
| ZERO_CONFIRMED | 17 | 0 | 0 | 17 |
| UNCERTAIN_LABEL | 1201 | 1031 | 170 | 0 |
| SMALL_CONFIRMED | 0 | 0 | 0 | 0 |
| SMALL_UNCERTAIN | 103 | 95 | 8 | 0 |
| MATERIAL_CONFIRMED | 1 | 0 | 0 | 1 |
| MATERIAL_UNCERTAIN | 190 | 170 | 20 | 0 |

- The tie layer is 1218 rows (80.6% of 1512): 17 certified exactly zero and
  1201 measured within 0.1 CNY but not certified. 98.6% of the measured ties
  are `UNCERTAIN_LABEL`, not `ZERO_CONFIRMED`.
- The small layer is 103 rows, all uncertain; no small difference is certified.
- The material layer is 191 rows (12.6%); 1 is certified (0.5% of material,
  0.07% of all rows).
- Across all rows, 18/1512 (1.2%) carry a confirmed label and 1494/1512
  (98.8%) carry an uncertainty label. The 17 confirmed zeros are exactly
  `0.0` CNY in the recorded gap.

The three trust levels are therefore distinct: `ZERO_CONFIRMED` is a tie
between two certified optimal dispatches (not a proof that every optimal
dispatch ties); `SMALL_UNCERTAIN` and `MATERIAL_UNCERTAIN` are measured values
on at least one relaxed dispatch; `MATERIAL_CONFIRMED` is a measured
difference between two certified optimal dispatches. `UNCERTAIN_LABEL` is a
measured near-tie that the solver cannot separate from noise and is not
forced into zero or a sign.

## 5. ESS14 325-vs-375

`PASS` — from `ESS14_solver_precision_audit.csv`, 27 usable states
(`|gap| > 0.1` CNY): 16 fit, 2 select, 9 holdout.

- 21 are material, 6 are small; every row is uncertain
  (`MATERIAL_UNCERTAIN` 21, `SMALL_UNCERTAIN` 6).
- 0 are pair-certified.
- The sign set is `[-1]`: 325 pays more than 375 in all 27, in every split.
- The gap range is -1.05 to -122.43 CNY; the nearest row sits 0.25 CNY from a
  class edge, so the uniform sign is not an artifact of the 0.1 CNY boundary.
- The five certified ESS14 pair measurements elsewhere are all exact zeros and
  none is usable: `2021-07-30|8` and `2021-11-29|11` on `375_vs_484`,
  `2021-10-06|2` and `2021-10-22|5` on `325_vs_484`, `2021-10-22|8` on
  `325_vs_375`.

So the measured ESS14 direction is uniform but uncertified on every usable
state. Whether the M8 seed-124 critic inversion is a model defect remains
`NOT_TESTED`; it needs a refit.

## 6. Direction consistency of 325 vs 375 in the certified sample

`NOT_TESTED` — seven `325_vs_375` measurements are pair-certified, and all
seven are exactly zero. There is no certified non-zero `325_vs_375`
measurement, so the certified sample cannot test the direction.
`M9A_plus_acceptance.json.direction_325_vs_375.verdict` is
`NOT_TESTED_NO_CERTIFIED_NONZERO_PAIR`.

In the uncertified sample the direction is not uniform either: 100 usable rows,
95 negative and 5 positive; the five positives are below 10 CNY, and four of
them are ESS27. The single certified non-zero pair anywhere in the sample is
the composite `325_vs_484` of Section 3, a single state; it does not establish
a direction for `325_vs_375`.

"Lower ask wins" therefore remains `INFERRED` from uncertified measurements,
not a certified property.

## 7. Where the solver cannot support a label

`PASS` — 1494 of 1512 pair rows (98.8%) are marked with an uncertainty label
and none is force-classified:

- `UNCERTAIN_LABEL` 1201 — measured `|gap| <= 0.1` CNY but not certified as a
  tie;
- `SMALL_UNCERTAIN` 103 — 0.1 to 10 CNY, at least one arm relaxed;
- `MATERIAL_UNCERTAIN` 190 — at least 10 CNY, at least one arm relaxed.

Every row records `pair_certified`, both arm flags, both relative gaps, both
objective bounds and the pair's absolute objective gap, so a reader can see
which side of the certification boundary each label sits on.

## 8. Preservation of M9-A and frozen material

`PASS` — M9-A's `paired_clears.csv` and `paired_dataset.npz` hashes match its
manifest (Section 0). This round added `reports/v8/m9a_plus/`,
`tools/audit_solver_precision_m9a_plus.py` and
`tests/test_m9a_plus_audit.py`; it edited no M9-A artifact and no frozen
source, market rule, reward scale, 375 reference or 10 CNY/day classifier
threshold. No Actor or Critic was trained, no `V8_candidate_002` manifest was
created or finalised, and no formal-RL authorisation was requested.

## 9. Limits

- `NOT_DERIVABLE` — a payoff-difference interval from the MIP incumbent and
  best bound (Section 2). The bounds are for the clearing objective.
- `NOT_TESTED` — settlement variation across multiple optimal dispatches.
  `ZERO_CONFIRMED` means the two returned optimal dispatches tie, not that all
  optimal dispatches do.
- `NOT_TESTED` — a second measurement run. The host stopped the one attempted;
  the reproduction against M9-A is exact, but run-to-run variation of relaxed
  arms was not independently measured.
- `NOT_TESTED` — behaviour outside the 18 recorded days and the three quotes.
- The 1395 relaxed arms were accepted at up to a 1% objective gap; their
  settled payoffs have no proximity guarantee to the objective optimum.
- `INFERRED` — the measured ESS14 sign and the lower-ask order, both from
  uncertified rows.

## 10. Consequence

The certified sample is thin and mostly zero: 18 pair measurements (1.2% of
1512), of which 17 are exact ties and 1 is a 10.24 CNY material difference;
1 of 191 material rows; 0 of 27 usable ESS14 states; and no certified non-zero
`325_vs_375` measurement. The measured signal that M9-B would fit — 191
material gaps, 27 ESS14 states, the lower-ask order — is almost entirely
uncertified, with 170 of the 190 uncertain material rows computed from two
relaxed dispatches.

That does not invalidate the data. It bounds what a differential critic can be
said to learn from it: a model fitted on these labels is fitted on measured
settlements, not on certified optimal settlements, and any M9-B result must
carry that layer rather than present the labels as exact. Whether to train on
the measured labels with the uncertainty recorded, or to first raise
certification (tighter MIP gap, more solver time, or a payoff-bounding
optimisation), is a review decision for M9-B and is not taken here.

M9-A+ ends here. M9-B is not started; no Actor or Critic is trained; no
`V8_candidate_002` is created or finalised; V7 and V8 candidate sets remain
frozen and unmodified.
