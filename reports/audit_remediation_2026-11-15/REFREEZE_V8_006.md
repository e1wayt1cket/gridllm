# Re-freeze record: `V8_candidate_006` (superseded)

**Correction, same day.** This candidate pinned an edit to
`src/training_contract_v7.py`, which the sealed v7 code manifest freezes. That
edit was reverted and the file restored byte-identical to its sealed hash
(`1a0b6d49`); candidate 006's manifest set therefore no longer matches the tree
and is archived unrun in
`reports/local_da_v8_2026-12-04/v8_candidate_006_manifests/`. The floor guard it
described lives in the pinned test `test_the_budget_is_refrozen_from_the_certificate`
instead. The live set is `V8_candidate_007` (`04ff0f8d`); see
`REFREEZE_V8_007.md`. The paragraph and table row below about
`src/training_contract_v7.py` describe what 006 contained, not what exists now.

Date: 2026-12-04. Config hash
`a4725fb33e049bfe99efaf7208a20d133973ca5433971213b4adc7666577c8af`.
Status at generation: `PENDING_PRETRAINING_VALIDATION` (the gate reports
`all_pass: true`, `budget_contract_ok: true`, `status: null`).

## What it supersedes

`V8_candidate_005` (`5e848e34`) was generated earlier the same day, after the
136-day certificate and the 12–15 round budget decision, and never finalised,
never run. Its manifest set is archived byte-for-byte in
`reports/local_da_v8_2026-12-04/v8_candidate_005_manifests/` with the digests in
`reports/local_da_v8_2026-12-04/v8_candidate_005_manifests_sha256.txt`. The 004
and 003 archives are unchanged.

## Why a re-freeze

The budget re-freeze moved `block_steps_per_seed_min` to 25920, and the audit
graded the effective step counter against that same number. The two were equal
only while the nominal minimum was 21600. Under the fixed calendar a correct
12-round pass carries 10 unqualified training days at their worst case and
lands at 23040 effective steps: above the 21600 floor, below the 25920 nominal
minimum. `audit_run` would have reported `FAIL` on
`block_steps_effective_at_floor` and `NO_GO_EXECUTION_SHORTFALL` for a run that
met the protocol, inviting exactly the backfill the policy forbids.

The full suite exposed it: `tests/test_audit_run_v8.py` failed 2 of 1778
against candidate 005's sources because its fixture hard-coded the old
900-episode / 10-round budget. Both the code and the fixture were wrong in the
same direction, and neither is a frozen historical artifact.

## What changed against candidate 005

| Field / file | Change |
| --- | --- |
| `accepted_candidate` / code candidate | `V8_candidate_005` -> `V8_candidate_006` |
| `budget.block_steps_effective_floor` | new, `21600` |
| `src/audit_run.py` | the effective-floor check reads the declared floor instead of `block_steps_per_seed_min` |
| `src/training_contract_v7.py` | (reverted) protocol 8 must declare a floor with `1 <= floor <= block_steps_per_seed_min` |
| `src/formal_training_v8.py` | candidate id, the new budget field, the overridden path |
| `tests/test_audit_run_v8.py` | fixture derives episodes, rounds and loss from the frozen config instead of literals |
| `tests/test_training_contract_v7.py` | the floor invariant, declared/unreachable/v7-untouched |
| `tests/test_formal_training_v8.py` | candidate id, the floor value, and that the certificate's worst case clears it |

Rounds, episodes, block-step bounds, reward, gamma, action, observation,
optimizer, data and split are unchanged. The data manifest hash is unchanged
(`62b526fc...`).

## Verification

- `PYTHONPATH=src python src/run_formal_training_v8.py --check` ->
  `accepted_candidate: V8_candidate_006`, every check `true`,
  `contract_violations: []`, `status: null`.
- `pytest tests/test_audit_run_v8.py tests/test_training_contract_v7.py
  tests/test_formal_training_v8.py tests/test_settlement_callgraph.py
  tests/test_price_certification_v8.py -q` -> 35 passed.
- Full suite run against candidate 006's sources before the pretraining
  validation record is written; its result is cited there, not here.

A launch is still refused: `status` is not `GO_FORMAL_TRAINING`. No run exists
under this candidate's config hash.
