# Re-freeze v7: the design review's findings and the pricing certificate

Protocol `v7`, candidate `V7_candidate_006`, config hash `1cc6cb49`. This
record supersedes `REFREEZE_V7_CONE_TOL.md` (`V7_candidate_004`, `0f35fed8`)
as the live manifest. `V7_candidate_005` was frozen and replaced within the
same day; its digest is kept in
`reports/local_da_v7_2026-11-23/v7_candidate_005_manifest_sha256.txt`. No
formal run and no formal round exists under any v7 hash.

## Why

A read-only review of v7 returned thirteen design findings. Most of them sat in
files the live manifest pins, so fixing them in place would have made
`code_sources_match` false against a manifest that already declared
`GO_FORMAL_TRAINING`; the gate was in fact already closed before the first fix
(left over from an earlier unpinned edit of four sources). The re-freeze is the
only route to a manifest that both matches the tree and was validated on it.

The review also produced the pricing stall that the launcher smoke hit: two of
its four days failed the *continuous pricing* solve with Gurobi status 13 while
holding a point, and the failure surfaced as `PRICE_SOLVE_FAILED` or
`BASELINE_INFEASIBLE` — a market label for a certificate miss.

## What changed, by finding

The numbering is the review's. Each line names the change and the test that
covers it; nothing in this section is inferred from a passing suite alone.

**1. A priced leg that flips no longer decides anything.** The award's
quantities are the exact complementary dispatch's, and settlement prices those
quantities at the conditional re-solve's LMP; the priced solve only prices.
Idle periods now keep *both* legs closed (`choose_directions(...,
idle_direction=0)`), so an idle award is not priced as if it had left a leg
open. A priced leg that flips is recorded as `direction_unstable` and the block
settles the award anyway; the objective gate (`gap` against
`gap_tolerance`) remains the failure condition. Tests:
`tests/test_local_da_env_v7.py::test_a_priced_leg_that_flips_is_recorded_and_not_fatal`,
`::test_the_step_settles_the_dispatched_legs_at_the_priced_prices`.

**2. The reward settles the dispatched quantities.** `block_payoffs(day,
dispatch, price, n_commit)` reads `dispatch["charge"]/["discharge"]` and
`pricing["lmp_cny_mwh"]`; a mismatch between the priced solve's legs and the
award cannot move money. Test: same file,
`::test_the_step_settles_the_dispatched_legs_at_the_priced_prices` (its two arms
deliberately disagree in quantity).

**3. One unit ledger.** `local_da_accounting.unit_cash` is the single
implementation of revenue, purchase, throughput cost at the unit's own
`degradation_cny_mwh`, and inventory valuation; `settle_day` and
`rl_da_env.block_payoffs` both call it. The env no longer keeps its own cycle
cost constant.

**4. acceptance_4 now walks the training path.** `tools/audit_local_da_v7.py`
`window_stack` clears every block through `clear_window` (the env's own
function and gap bound), carries the clamped dispatched SOC into the next
block, and records the day path's construction beside it.

**5. acceptance_5 maps blocks to absolute periods.** Each block's committed
prices are compared against the day's own price at `block * BLOCK_SIZE`, not
against a continuously repeated prefix, so a failed block no longer shifts
every later comparison.

**6. acceptance_6 measures the trainer's hinge.** `calibrate_dev_penalty_v7`
names `advantage_hinge_delta` and `hinge_twin_gap_weight`, and
`audit_local_da_v7`'s verdict requires `selected_weight ==
DAV7ExperimentConfig().anchor_weight` as well as `gradient_share <= 0.50`. Every
positive weight on the grid narrowed the probed policy past the rule's
tolerances, so the calibrated value is `0.0` and the experiment config's
`anchor_weight` is `0.0`; both agree, and the check would fail if either moved.

**7. Aborts order the selection.** `train_local_da_v7.selection_key` sorts
`(aborted_days ascending, mean_fleet_delta descending)` with an unscored round
below every scored one, and `best` uses the same key as the improvement streak.
Tests: `tests/test_local_da_v7_training.py::test_an_aborted_day_outranks_a_higher_mean_on_fewer_cleared_days`,
`::test_an_unscored_round_ranks_below_every_scored_one`,
`::test_the_run_best_is_selected_by_the_same_key_as_the_streak`.

**8. One episode counter.** An attempt consumes its slot whether or not it
clears: `train_day` counts the episode, and the launcher reads
`trainer.episodes` for the aborted row instead of keeping a second counter. A
resume starts at the checkpoint's exact episode, so a partial round keeps its
remaining days (`tests/test_train_da_gate_resume.py`).

**9. The launch refuses a self-contradicting budget.** `budget_problems`
rejects `min_rounds < 1`, `min_rounds > exposures` and an `exposures` outside
`[min_rounds, max_rounds]` before a directory exists, and `resume_rule_checks`
compares `early_stop_patience`, `min_rounds`, `max_rounds`, `exposures`,
`max_episodes` and `seconds` against the started run. Tests:
`tests/test_local_da_v7_training.py::test_the_budget_refuses_fewer_exposures_than_rounds`,
`::test_a_resume_refuses_a_changed_environment`,
`tests/test_train_da_gate_guards.py::test_resume_rule_checks_refuse_any_difference_or_missing_key`.

**10. Provenance records what the run was run under.** The manifest separates
the action spec (`storage_quote_v5`, four entries) from the quote map
(`linear_core_v1`) instead of labelling both with the parent's name; the v5
action spec is what `DAV7ExperimentConfig` declares. `run_manifest.json`
records the solver `seconds` and `gap_tolerance`, and is written through
`json_safe` with `allow_nan=False`, so a non-finite value becomes `null` rather
than an invalid JSON token. Test:
`tests/test_local_da_v7_training.py::test_a_non_finite_record_is_written_as_null`.

**11. The observation's constant dimensions are disclosed.** `rl_spec_v7`'s
observation docstring states that `load_feat`, `re_feat` and `slr_norm` are
identically zero on the four-battery fleet and are kept only because the spec is
shared. The interface is unchanged; removing a dimension is a protocol change
for a later candidate.

**12. The v7 trainer validates rather than overwrites.** `DAV7ExperimentConfig`
declares `action_schema` and `ALLOWED_ACTION_SCHEMAS`, and the parent's
`__post_init__` validates against the subclass's tuple; `DAGateTrainerV7`
refuses an `obs_spec` or `action_spec` naming another box instead of silently
replacing it.

**13. The small items.** `all_pass` in the validation record walks booleans at
any depth (`flag_values`); the qualification count comes from
`training_contract_v7.EXPECTED_COUNTS`, not a literal; the six declared
exceptions are re-checked against their own measurement file
(`declared_exceptions_measured`); the v7 contract no longer re-derives the v6
checks and filters by string.

## The pricing certificate

`ClearingModel.solve(prices=True)` on a non-exact model now retries once at
`PRICE_BARRIER_TOL_RETRY = 1e-7` when the barrier stopped at `GRB.SUBOPTIMAL`
while holding a solution, and restores `PRICING_BARRIER_TOL = 1e-8`
afterwards so the retry does not loosen later solves. The exact model keeps its
stricter `BarQCPConvTol`.

Measured on the day the launcher smoke aborted, 2021-11-12 block 16:

| tolerance | status | objective vs the award | cone residual |
| --- | --- | --- | --- |
| `1e-8` | 13 | certificate not reached | — |
| `1e-7` (retry) | optimal | `+1.49e-4` CNY (`3e-8` relative) | `7.53e-6`, inside the 1e-5 bound |
| `1e-6` | optimal | — | `3.07e-5`, outside the 1e-5 bound |

The same stall reproduces with `idle_direction` 0, 1 and -1, so it is not a
consequence of the both-legs-closed pricing change. The relabel failure it
produced was `PRICE_SOLVE_FAILED` on the validation day and
`BASELINE_INFEASIBLE` on a training episode; `BASELINE_INFEASIBLE` covers any
baseline-arm failure, including a pricing stall, which is why the label
mislead.

The pre-retry evidence is kept: `launcher_smoke_aborted_run.json` and
`launcher_smoke_aborted_run_episodes.csv`. After the change the launcher smoke
reports `aborted_days: 0` with one retried block in one training episode and
two in one validation day
(`reports/local_da_v7_2026-11-23/RESULTS.md`).

The retry is necessary and not sufficient. A 60-episode run on the same
sources aborted `2021-11-12` block 18 under a different policy's quotes, and
the replay shows the retry itself returning status 13 with the solver's own
bounds 1.5e-7 apart in relative terms and the pricing objective within 1.4e-7
of the award's: the prices are the award's prices, and the refusal is the
missing certificate alone. `clear_window`'s objective test would pass it; its
`Status == OPTIMAL` test does not. One of 16 evaluated validation days was
lost this way. Accepting a declared gap on the pricing model, the way
`gap_tolerance` already treats the exact model, is a protocol decision for a
later candidate and is not taken here.

## The library re-measurement

`reports/local_da_v7_2026-11-23/qualification_cone_tol/` measures all 136
library days on the final construction:

| Item | Count |
| --- | --- |
| Days measured | 136 |
| Pricing solves optimal | 136 |
| Pricing solves retried | 0 |
| `SMOOTH_PASS` | 115 |
| `SUBGRADIENT_PASS` | 13 |
| `NONSMOOTH_OR_FAILED` | 8 |
| Label-qualified | 128 |
| Settle-qualified | 122 |

The table in `REFREEZE_V7_CONE_TOL.md` is not comparable with this one: the
pricing model's construction changed (idle periods now price with both legs
closed), which moves every derivative the probes measure.

Six days are label-qualified but not settle-qualified, and each fails only
`cone_tightness_max_mw2`. They are declared, with their measurement, in
`tools/make_pretraining_validation_v7.py`, and
`reports/local_da_v7_2026-11-23/qualification/cone_exceptions.json` holds the
per-day numbers:

| Day | Block | Pricing cone residual | Exact model's cone | `ac_replay` |
| --- | --- | --- | --- | --- |
| 2022-10-02 | holiday | 1.32e-5 | 1.5e-7 | 7.4e-9 pu |
| 2021-12-05 | train | 1.33e-5 | 1.2e-6 | 3.3e-9 pu |
| 2022-11-04 | train | 1.51e-5 | 3.3e-7 | 1.9e-9 pu |
| 2022-12-02 | train | 6.03e-5 | 1.8e-7 | 3.7e-9 pu |
| 2021-12-25 | validation | 1.05e-5 | 4.0e-7 | 1.7e-9 pu |
| 2021-12-08 | validation | 1.15e-5 | 8.2e-7 | 2.7e-9 pu |

Every other audit item on both models stays at or below 2.8e-9. The exact
model's audit passes on all six; the pricing model's cone residual is the only
item outside the 1e-5 bound. Re-pricing the six at `NumericFocus=3` was
measured during this review: five of the six clear the bound, `2022-10-02`
still does not (`1.29e-5`), and `2021-12-05` loses its price label. That trade
is not taken.

## Gate proof

`PYTHONPATH=src python src/run_formal_training.py --config-dir
reports/v2_cy_jn_2025/formal_training_v7 --check`:

```
data_payload_matches true     code_sources_match true
code_tests_match true         config_hash_matches true
data_manifest_hash_matches true   code_manifest_hash_matches true
budget_contract_ok true       library_counts true
all_disjoint true             legacy_label_declared true
h2_declared true              all_pass true
status: GO_FORMAL_TRAINING    accepted_candidate: V7_candidate_006
config_sha256: 1cc6cb49...    contract_violations: []
```

`training_readiness_status` was written by `--finalize` from
`reports/v2_cy_jn_2025/formal_training_v7/pretraining_validation_results.json`,
which `tools/make_pretraining_validation_v7.py` assembled from the evidence in
`reports/local_da_v7_2026-11-23/` and the gate's own checks. It reports
`all_pass: true` with no failed key.

## Tests

- `pytest tests/test_local_da_market.py tests/test_local_da_env_v7.py -q` —
  `44 passed` on the final `local_da_clearing` construction.
- Full suite, `pytest tests/ -q` — `1595 passed, 1 failed, 53 deselected in
  712 s`. The failure is
  `tests/test_formal_ensemble.py::test_every_consumer_reads_the_declared_comparison_set`,
  failing inside `make_rot_comparison_figures` at `matplotlib.use("Agg")`:
  the `energy_env` interpreter's `matplotlib` is a namespace package
  (`matplotlib.__file__ is None`). The same test passes under the base
  interpreter (`1 passed in 3.7 s`), so the failure is the environment, not
  the tree.
- The gate's `code_tests_match` hashes the pinned tests, so a pinned test
  edited without regenerating the manifest also fails there.

## Rollback

The superseded candidate is identified by digest only
(`reports/local_da_v7_2026-11-23/v7_candidate_00{4,5}_manifest_sha256.txt`);
there is no file copy of the 005 set, and `make_formal_training_manifests.py`
refuses to overwrite an existing set. A rollback is therefore another candidate
id with a regenerated set, not a restore.

## Not validated

- No formal run exists under `1cc6cb49`; `run_formal_training.py --seed` has
  not been exercised against this manifest, because setting the readiness
  status is what this record does.
- The retry rate over a formal run is bounded only by the launcher smoke
  (three blocks across two episodes and two validation days), the library
  measurement (zero across 136 days) and the 60-episode run (one day lost after
  the retry also failed to certify).
- `direction_unstable` is recorded but gates nothing; the argument that it
  cannot move money rests on the settlement using the award's quantities,
  which is tested, not on a run in which it occurred.
- The 2022-12-02 residual (6.03e-5) is six times the bound, the worst of the
  six; the declaration does not explain why that day's barrier stops furthest
  from its certificate, only that the physical state checks out.
- The observation's three constant dimensions are documented, not removed.
