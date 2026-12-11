# M8: Phase 4 execution record

Date: 2026-11-30. Scope: the v8 environment, its failure handling, the fixed-375
hinge reference, the reward/KPI separation and the reused budget contract. The
plan is `M8_phase4_implementation_plan.md`; this record reports what ran.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 1. What exists and what ran

| Item | Verdict | Evidence |
| --- | --- | --- |
| The v7 gate still passes after the v8 additions | `PASS` | `python src/run_formal_training.py --check` → `all_pass: true`, `budget_contract_ok: true`, `code_sources_match: true`, `code_tests_match: true`, `status: GO_FORMAL_TRAINING`, hash `07ab27f7` |
| The v8 env, gate and entry point construct and expose the v8 specs | `PASS` | `tests/test_rl_da_env_v8.py` and `tests/test_rl_da_gate_v8.py` → 19 passed |
| A `SUBOPTIMAL` price inside the frozen tolerance may price the award; a genuine mismatch still fails | `PASS` | `price_acceptance` boundary tests: delta exactly at `max(0.01, obj*1e-6)` accepted, one unit beyond refused; no price vector and no incumbent refused; `CLEAR_UNPROVEN` left untouched |
| The hinge replaces only the anchored agent's quote with 375 | `PASS` | `test_the_hinge_replaces_only_the_anchored_agent` |
| The anchor stays truthful while the reference is 375 | `PASS` | anchor at truthful `0.0`, at 375 `(375/900)^2 = 0.17361` |
| The environment's stored reference arm posts 375 on every unit | `PASS` | `test_the_reference_arm_posts_375_on_every_unit` captures both `window_day_v8` calls |
| A failed reference clear is `REFERENCE_INFEASIBLE`, not a silent zero | `PASS` | `test_a_failed_reference_clear_is_its_own_failure` |
| Training reward and reported KPI are separate code paths | `PASS` | `tools/audit_reward_separation_v8.py`; `tests/test_reward_separation_v8.py` |
| The budget and data blocks are the v7 ones verbatim | `PASS` | `test_the_budget_and_data_blocks_are_the_v7_ones_verbatim` |
| The v8 config differs from v7 only at `OVERRIDDEN` | `PASS` | plan §14, re-run in `test_the_config_differs_only_at_the_declared_fields` |
| A temporary v8 manifest round trip reaches the gate | `PASS` | `--out <tmp>` then `--check` → protocol 8, `V8_candidate_001`, `all_pass: true`, `budget_contract_ok: true`, `status: null` |
| The v8 gate runs the v7 contract on the v8 config | `PASS` | injecting `terminal_soc.final` yields `budget_contract_ok: false`, `terminal_soc_final_declared` |
| Every Phase 4 file is an addition; no v7 pinned source was edited | `PASS` | `git status --short` shows the v8 modules and tests as untracked; the v7 manifest's `code_sources_match: true` hashes the untouched bytes |
| The v8 `SOURCE_FILES` and `TESTS` cover the 4a modules | `PASS` | `formal_training_v8.SOURCE_FILES` lists `rl_da_env_v8.py`, `rl_da_gate_v8.py`, `train_local_da_v8.py` and the v7 modules they import |
| The real v8 manifests pass the gate | `PASS` | `make_formal_training_manifests_v8.py --out reports/v2_cy_jn_2025/formal_training_v8` then `run_formal_training_v8.py --check` → protocol 8, `V8_candidate_001`, hash `302fd4c3`, `all_pass: true`, `budget_contract_ok: true`, `code_sources_match: true`, `code_tests_match: true`, `status: null` (not finalised), no contract violations |
| The v7 gate still passes after the v8 directory exists | `PASS` | `run_formal_training.py --check` → `all_pass: true`, `code_sources_match: true`, `status: GO_FORMAL_TRAINING`, hash `07ab27f7` |

Test commands:

```
python -m pytest tests/test_rl_da_env_v8.py tests/test_rl_da_gate_v8.py -q
  -> 19 passed
python -m pytest tests/test_reward_separation_v8.py tests/test_formal_training_v8.py \
    tests/test_rl_da_env_v8.py tests/test_rl_da_gate_v8.py -q
  -> 32 passed
python -m pytest tests/test_calibrate_dev_penalty_v8.py -q
  -> 4 passed
python src/calibrate_dev_penalty_v8.py
  -> selected 0.05, share 0.278, not collapsed
python src/make_formal_training_manifests_v8.py \
    --out reports/v2_cy_jn_2025/formal_training_v8 \
    --calibration reports/v8/calibration/anchor_weight_v8.json
  -> wrote reports/v2_cy_jn_2025/formal_training_v8
python -m pytest tests/test_formal_training_v8.py tests/test_da_quote_map_v8.py \
    tests/test_rl_spec_v8.py tests/test_local_da_band_v8.py \
    tests/test_local_da_benchmark_v8.py tests/test_local_da_settlement_v8.py \
    tests/test_rl_da_env_v8.py tests/test_rl_da_gate_v8.py \
    tests/test_reward_separation_v8.py tests/test_calibrate_dev_penalty_v8.py \
    tests/test_training_contract_v7.py tests/test_frozen_guard.py \
    tests/test_local_da_env_v7.py tests/test_rl_da_gate_v7.py -q
  -> 153 passed, 2 deselected
```

## 2. The two pricing arms

`price_acceptance` repeats the frozen code's own tolerance rather than loosening
it: `max(0.01, |objective| * 1e-6)`, widened by `gap_tolerance` only when the
dispatch was accepted inside the gap bound. The accepted record carries
`price_status: "SUBOPTIMAL"`, `price_solver_status` and `price_objective_delta`;
nothing rewrites the status to `OPTIMAL`. A record whose objective is one unit
past the bound still fails with `OBJECTIVE_MISMATCH`.

## 3. The anchor-weight recalibration

`PYTHONPATH=src python src/calibrate_dev_penalty_v8.py` — one fixed v8 training
day, no learning, the v8 trainer, the hinge referenced to 375 and the anchor to
truthful. The record is `reports/v8/calibration/anchor_weight_v8.json`.

| λ | gradient share | quote spread | mean quantity MW | corner fraction | price deviation |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 0.000 | 170.08 | 0.305 | 0.562 | 1.104 |
| 0.01 | 0.056 | 151.64 | 0.396 | 0.812 | 0.811 |
| 0.05 | 0.278 | 159.39 | 0.400 | 0.938 | 0.669 |
| 0.10 | 0.556 | 159.41 | 0.400 | 0.938 | 0.669 |
| 0.25 | 1.390 | 159.20 | 0.400 | 0.938 | 0.668 |
| 0.50 | 2.781 | 158.39 | 0.400 | 0.938 | 0.661 |
| 1.00 | 5.562 | 0.000 | 0.400 | 1.000 | 0.000 |

`PASS` — the rule selects `0.05`: the largest weight whose gradient share
`0.278` stays under the `0.50` cap, whose quote spread `159.39` stays above the
no-penalty floor `119.06`, whose mean quantity `0.400` MW stays above the
`0.200` floor, and which does not collapse. `0.10` and above claim more than
half the economic gradient; `1.00` is the collapse case, with a zero spread and
every quote at truthful, and the explicit collapse check refuses it.

`PASS` — `DAV8ExperimentConfig.anchor_weight` is set to `0.05`, and
`test_the_default_weight_is_the_calibration_record` refuses a drift from the
record.

`NOT_TESTED` — whether `0.05` is the best weight for a trained policy. The probe
holds an untrained actor and a frozen critic, so it measures the initial
gradient share, not a learning outcome; the same limit applies to the v7
calibration it mirrors.

## 4. The charge leg: measurement, no change

`tools/measure_charge_leg_v8.py` clears the first training day (`2021-06-04`)
under two quote sets and compares the clearing's charge term
`(degradation - charge_price) * ch * dt` with the same energy at the cleared
nodal LMP.

Six blocks scanned (`0, 3, 6, 11, 15, 20`) → **zero** charging at both the
truthful and the 375 quote, so the charge leg is inactive in the training
window. The window clears with no terminal storage value, so a unit has nothing
to charge for and discharges its carried energy instead.

Full-day clear, the only horizon where charging can pay for a later discharge:

| Arm | Unit | Charge MWh | Simultaneous periods | Clearing term CNY | Nodal cost CNY | Difference CNY |
| --- | --- | --- | --- | --- | --- | --- |
| truthful | ESS27 | 0.100 | 0 | 10.00 | 11.04 | 1.04 |
| truthful | ESS9/14/17 | 0.000 | 0 | 0.00 | 0.00 | 0.00 |
| fixed 375 | ESS27 | 0.000 | 0 | 0.00 | 0.00 | 0.00 |

`PASS` — measured, and the measurement is what the tool reports.
`NOT_TESTED` — the sign or size of the mismatch on a day with material
charging; one day and one charging unit cannot establish a general magnitude.
The tool compares against the clearing LMP, not the settlement's adjusted
storage price, so the number is a clearing-side difference, not a settlement
ledger difference.

`BLOCKED` — any change to the charge term. The observed difference is 1.04 CNY
on 0.1 MWh with no simultaneous charge and discharge, so there is no measured
subsidy to correct; a formula change would be an economic-model change with no
supporting measurement.

## 5. Rollback

Every Phase 4 file is an addition; nothing under `reports/v2_cy_jn_2025/
formal_training_v7/`, no v7 pinned source and no v7 run directory is written.
Deleting the paths below restores the tree to its pre-Phase-4 state, and the v7
manifest's `code_sources_match: true` is the operative check that no pinned byte
moved.

```
src/formal_training_v8.py src/make_formal_training_manifests_v8.py
src/run_formal_training_v8.py src/rl_da_env_v8.py src/rl_da_gate_v8.py
src/train_local_da_v8.py src/da_quote_map_v8.py src/rl_spec_v8.py
src/local_da_days_v8.py src/local_da_settlement_v8.py
src/local_da_benchmark_v8.py src/calibrate_dev_penalty_v8.py
tests/test_formal_training_v8.py tests/test_rl_da_env_v8.py
tests/test_rl_da_gate_v8.py tests/test_reward_separation_v8.py
tests/test_calibrate_dev_penalty_v8.py tests/test_da_quote_map_v8.py
tests/test_rl_spec_v8.py tests/test_local_da_band_v8.py
tests/test_local_da_benchmark_v8.py tests/test_local_da_settlement_v8.py
tools/audit_reward_separation_v8.py tools/measure_charge_leg_v8.py
reports/v2_cy_jn_2025/formal_training_v8/ reports/v8/calibration/
reports/v8/M8_phase4_implementation_plan.md reports/v8/M8_phase4_execution.md
```

`PASS` — every path above is untracked in `git status`, and the v7 gate reports
`code_sources_match: true`, so the v7 frozen bytes are unchanged.

## 6. Not tested

- `NOT_TESTED` — whether the critic can separate 325, 375 and 484 on the same
  state within a usable error. No trained v8 critic exists; the hinge is
  defined and tested, its valuation accuracy is not.
- `NOT_TESTED` — whether the 375 hinge improves learning. No v8 policy exists.
- `NOT_TESTED` — the charge-leg mismatch on any day with material charging; one
  day and one charging unit.
- `NOT_TESTED` — the real v8 directory reaching `status: GO_FORMAL_TRAINING`.
  That status is written only by `--finalize` from a pretraining validation
  record produced on v8 sources, which is a Phase 5 artifact; `--check` reports
  `all_pass: true` and `status: null` today.
- `NOT_TESTED` — the whole `tests/` tree in one run. The run was started and
  the harness killed it under host memory pressure before it reported; it is
  not a result. The 153-test v8/v7 subset above passed, and the two formal
  gates are green.
- `BLOCKED` — any formal launch. Not authorised in this phase.

