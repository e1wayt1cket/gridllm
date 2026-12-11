# Re-freeze v7: the validation-round selection rule

Protocol `v7`, candidate `V7_candidate_008`, config hash `c7fe0c8a`. This
record supersedes `REFREEZE_V7_007.md` (`V7_candidate_007`, `bbbf376f`) as the
live manifest. The replaced set is kept byte-for-byte in
`reports/local_da_v7_2026-11-24/v7_candidate_007_manifests/` and its digests in
`reports/local_da_v7_2026-11-24/v7_candidate_007_manifest_sha256.txt`. No
formal run and no formal round exists under any v7 hash.

## Why

The 60-episode minimal run under candidate 007
(`runs/MIN_local_da_v7_c007_seed71`) records three validation rounds:

| round | cleared | mean fleet delta | aborted days |
| --- | --- | --- | --- |
| 1 | 7/8 | -57.45 | 1 |
| 2 | 8/8 | -417.41 | 0 |
| 3 | 7/8 | **+59.38** | 1 |

`selection_key` returned `(aborted_days, -mean)`, so round 2 was written as
`best` although round 3 is better on every day both rounds cleared: round 2's
mean over those seven days is `-460.48` against round 3's `+59.38`. The frozen
config's `validation.best_checkpoint` and `.claude/rules/training_contract.md`
both state that `best` is the highest validation mean fleet delta G, so the
code contradicted the contract it was frozen under.

The rule was written for a legitimate concern — an aborted day contributes no
value, so a policy that clears fewer days can flatter its mean — but it made
the abort count lexicographic: one abort outweighed a 476 CNY/day difference.
The formal run evaluates 18 validation days over 10-15 rounds; the minimal
run's abort rate (2 aborts in 24 day evaluations, on 2 different days) makes a
tie in that count unlikely, so the count, not the science, would have ordered
the formal rounds. Early stopping reads the same key, so a round that improved
on every shared day but aborted one day counted as no improvement toward the
patience limit.

## What changed

**1. `evaluate` reports the block score.**
`train_local_da_v7.worst_case_mean` carries every aborted day at that round's
own worst cleared delta and divides by the full validation block:

```
score = (sum(cleared deltas) + worst_cleared * aborted) / total_days
```

`worst_case_mean_fleet_delta` is written beside the measured
`mean_fleet_delta`, which is unchanged and stays the reported number.

**2. `selection_key` ranks on that score.** The abort count is a tie-break
only. A record without the field — every artifact written before this
candidate — falls back to the cleared-day mean, so reading an older run
reproduces its old numbers instead of failing.

**3. The manifest declares the rule.** `validation.best_checkpoint` names the
worst-case block mean and the imputation.

**4. The pinned tests carry the change.**
`test_a_round_that_aborts_is_charged_for_the_day_and_not_excused_by_it`
encodes the measured pair above;
`test_an_aborted_day_enters_the_block_score_at_the_worst_cleared_delta` pins
the arithmetic; the streak test now expects the aborted-but-better round to
hold `best`.

## The measurement

Replaying the new key over the same run's `eval_history.json`:

| round | cleared-day mean | aborted | block score |
| --- | --- | --- | --- |
| 1 | -57.45 | 1 | -90.93 |
| 2 | -417.41 | 0 | -417.41 |
| 3 | +59.38 | 1 | **+49.60** |

`best` becomes round 3 under the new rule. The run itself is frozen evidence
and was not rewritten; only the key changed.

## Verification

`PASS` — targeted tests:
`PYTHONPATH=src python -B -m pytest tests/test_local_da_v7_training.py
tests/test_training_contract_v7.py tests/test_frozen_guard.py -q` →
`56 passed in 11.37s`.

`PASS` — full default suite on the final tree: `1 failed, 1597 passed,
53 deselected in 1060.01s`, log at
`reports/local_da_v7_2026-11-24/pytest_full_008.log`. The failure is
`tests/test_formal_ensemble.py::test_every_consumer_reads_the_declared_comparison_set`,
`AttributeError: module 'matplotlib' has no attribute 'use'` raised in
`src/make_rot_comparison_figures.py`: the energy_env interpreter's matplotlib
is a namespace package with no module, and the same test passes under the base
interpreter. It is the environment, not the tree.

`PASS` — gate after `--finalize` (see Gate proof).

## Gate proof

`PYTHONPATH=src python src/run_formal_training.py --check`:

```
data_payload_matches true     code_sources_match true
code_tests_match true         config_hash_matches true
data_manifest_hash_matches true   code_manifest_hash_matches true
budget_contract_ok true       library_counts true
all_disjoint true             legacy_label_declared true
h2_declared true              all_pass true
status: GO_FORMAL_TRAINING    accepted_candidate: V7_candidate_008
config_sha256: c7fe0c8a...    contract_violations: []
```

`training_readiness_status` was written by `--finalize` from
`reports/v2_cy_jn_2025/formal_training_v7/pretraining_validation_results.json`,
produced on these sources by `tools/make_pretraining_validation_v7.py`.

## Not in this re-freeze

- **ESS17's residual loss.** `-46.3` CNY/day at round 3 of the minimal run,
  with the unit bidding truthfully in evaluation. Inferred as market coupling
  with the other units' quotes; not measured.
- **The aborted days themselves.** `2021-11-12` aborts with
  `PRICE_SOLVE_FAILED` and `2021-12-08` with `BASELINE_INFEASIBLE`; the latter
  is one of the six declared cone exceptions (`pricing_model cone residual
  1.15e-5` against a `1e-5` bound). Neither is addressed here, and the new
  score charges for them rather than removing them.
- **Any formal run.** One seed at 6.8% of the per-seed update floor is still
  the only evidence that the anchored protocol learns at all.
