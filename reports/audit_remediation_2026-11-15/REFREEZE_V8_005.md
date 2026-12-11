# Re-freeze record: `V8_candidate_005`

Date: 2026-12-04. Config hash
`5e848e34d0afdb104c716d2af9f8194994891dd6f391af1fa0ce58bc43e3f877`.
Status at generation: `PENDING_PRETRAINING_VALIDATION` (the gate reports
`all_pass: true`, `budget_contract_ok: true`, `status: null`).

## What it supersedes

`V8_candidate_004` (`04c00186`) was generated on 2026-12-03 after the P0
remediation and never finalised, never run. Its manifest set is archived
byte-for-byte in
`reports/local_da_v8_2026-12-04/v8_candidate_004_manifests/` with the digests
in `reports/local_da_v8_2026-12-04/v8_candidate_004_manifests_sha256.txt`.
Candidate 003's archive of 2026-12-03 is unchanged.

## Why a re-freeze

Two changes landed after candidate 004's manifests were generated:

1. **The 136-day per-period certificate is complete.** 136/136 days,
   `per_period_v1`, 480 probes each, zero `INCOMPLETE`, 116 settlement-eligible.
   The 90-day training block has 80 eligible days, so a pass yields at worst
   1920 effective block steps and the 21600 floor needs 12 rounds
   (`reports/v8/qualification_report.md`).
2. **The budget block was re-frozen at the user's decision of 2026-12-04**:
   `minimum_rounds: 12`, `exposures_per_day_max: 15`, episodes 1080–1350,
   nominal block steps 25920–32400. The previous 10-round floor could yield at
   most 19200 effective steps, below the floor, so it could not be met by any
   run.
3. The settlement-eligibility regression test for `2022-10-02` was added to
   the pinned `tests/test_settlement_callgraph.py` after 004 was generated.

## What changed against candidate 004

Verified by `tests/test_formal_training_v8.py`, which strips the declared
fields and asserts nothing else drifts:

| Field | Change |
| --- | --- |
| `accepted_candidate` / code candidate | `V8_candidate_004` -> `V8_candidate_005` |
| `budget.minimum_rounds` | 10 -> 12 |
| `budget.exposures_per_day_min` | 10 -> 12 |
| `budget.episodes_per_seed_min` | 900 -> 1080 |
| `budget.block_steps_per_seed_min` | 21600 -> 25920 |
| source pins | `formal_training_v8.py` changed (candidate id, budget override, overridden list) |
| test pins | `tests/test_formal_training_v8.py` (candidate id, budget assertions), `tests/test_settlement_callgraph.py` (2022-10-02 regression) |

`exposures_per_day_max`, `episodes_per_seed_max`, `block_steps_per_seed_max`,
reward, gamma, action, observation, optimizer, data and split are unchanged.
The data manifest hash is unchanged (`62b526fc...`), so the library, split and
certificate are the candidate 004 ones.

## Gate state

`PYTHONPATH=src python src/run_formal_training_v8.py --check` reports
`accepted_candidate: V8_candidate_005`, `all_pass: true`,
`budget_contract_ok: true`, `code_sources_match: true`,
`code_tests_match: true`, `status: null`. A launch is still refused: `status`
is not `GO_FORMAL_TRAINING` until the pretraining validation is assembled and
`--finalize` is run.

No run exists under this candidate's config hash.
