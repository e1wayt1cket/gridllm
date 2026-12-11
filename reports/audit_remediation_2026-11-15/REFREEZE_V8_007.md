# Re-freeze record: `V8_candidate_007` (superseded)

**Superseded, same day.** Candidate 008 adds shortfall attribution, validation
coverage and the declared certificate scope, which changes pinned sources and
tests; 007's set is archived unrun in
`reports/local_da_v8_2026-12-04/v8_candidate_007_manifests/`. The live set is
`V8_candidate_008` (`fb77ed15`); see `REFREEZE_V8_008.md`. Everything below
describes 007 as generated.

Date: 2026-12-04. Config hash
`04ff0f8dee4e2cf42a24c1bf7b1e76e2ed2fb27fd11ced4f3c252481a1fd3fb1`.
Status at generation: `PENDING_PRETRAINING_VALIDATION` (the gate reports every
check `true`, `contract_violations: []`, `status: null`).

## What it supersedes

- `V8_candidate_006` (`a4725fb3`), generated earlier the same day and never
  finalised, never run. Archived byte-for-byte in
  `reports/local_da_v8_2026-12-04/v8_candidate_006_manifests/` with the digests
  in `reports/local_da_v8_2026-12-04/v8_candidate_006_manifests_sha256.txt`.
  It was withdrawn because it pinned an edit to `src/training_contract_v7.py`,
  a file the sealed v7 code manifest freezes.
- `V8_candidate_005` (`5e848e34`) and `V8_candidate_004` (`04c00186`), both
  never finalised and never run, archived alongside under
  `reports/local_da_v8_2026-12-04/v8_candidate_00{4,5}_manifests/`.

`src/training_contract_v7.py` and `tests/test_training_contract_v7.py` were
restored byte-identical to the hashes the sealed v7 manifest pins
(`1a0b6d49`, `72d65814`).

## The defect this candidate fixes

The budget re-freeze set `block_steps_per_seed_min` to 25920 while `audit_run`
graded the effective step counter against that same number. The two agreed only
while both were 21600. Under the fixed calendar a correct 12-round pass loses
the certificate's ten unqualified training days at worst case and lands at
23040 effective steps: above the 21600 floor, below the 25920 nominal minimum.
The audit would have reported `NO_GO_EXECUTION_SHORTFALL` for a compliant run.

The full suite found it: `tests/test_audit_run_v8.py` failed 2 of 1779 against
candidate 005's sources, because its fixture hard-coded the old 900-episode /
10-round budget while the code read the new one.

## What changed against candidate 005

| Field / file | Change |
| --- | --- |
| `accepted_candidate` / code candidate | `V8_candidate_005` -> `V8_candidate_007` |
| `budget.block_steps_effective_floor` | new, `21600` |
| `src/audit_run.py` | the effective-floor check reads `block_steps_effective_floor` (falling back to `block_steps_per_seed_min` for older sets) and reports it |
| `src/formal_training_v8.py` | candidate id, the new budget field, the overridden path |
| `tests/test_audit_run_v8.py` | the fixture derives episodes, rounds and the loss from the frozen config instead of literals |
| `tests/test_formal_training_v8.py` | candidate id; the declared floor; and that the certificate's worst case (10 unqualified days over 12 rounds) still clears it |

Rounds, episodes, block-step bounds, reward, gamma, action, observation,
optimizer, data and split are unchanged. The data manifest hash is unchanged
(`62b526fc...`).

The floor's reachability is guarded by the pinned test above rather than by the
budget contract, because `src/training_contract_v7.py` is frozen and editing it
would break the sealed v7 set.

## Verification

- `PYTHONPATH=src python src/run_formal_training_v8.py --check` ->
  `accepted_candidate: V8_candidate_007`, every check `true`,
  `contract_violations: []`, `status: null`.
- `pytest tests/test_audit_run_v8.py tests/test_training_contract_v7.py
  tests/test_formal_training_v8.py tests/test_settlement_callgraph.py
  tests/test_price_certification_v8.py -q` -> 32 passed.
- Full suite under the protocol interpreter (`.conda/envs/energy_env`, Python
  3.10.20): **`BLOCKED`**, not a pass. The host stopped the run for low memory
  before it completed (`reports/local_da_v8_2026-12-04/candidate_007_pytest_energy_env.log`
  holds the partial run). The pretraining validation record is not written
  until that suite passes.

A launch is still refused: `status` is not `GO_FORMAL_TRAINING`. No run exists
under this candidate's config hash.
