# Candidate 008 freeze record: prepared, not finalised

Date: 2026-12-04. Status: **BLOCKED**, not finalised. `V8_candidate_008`
(config hash `fb77ed15`) is generated and its gate reports every check `true`
with `contract_violations: []`, but `status` is `null`, so the launcher refuses
every seed. The pretraining validation record is **not written**: the full
default suite under the protocol interpreter has not run for this candidate.

## Where things stand

- Certificate: 136/136 library days measured, `per_period_v1`, 480 probes each,
  zero `INCOMPLETE`, 116 settlement-eligible; 80 of the 90 training days.
  `reports/v8/qualification_report.md`.
- Budget, re-frozen at the user's 2026-12-04 decision: 12–15 rounds, 1080–1350
  episodes, 25920–32400 nominal block steps, declared effective floor 21600.
  A 12-round pass with the certificate's worst case (10 days × 24 blocks × 12)
  gives 23040, a 1440 margin.
- No run exists under any v8 hash except `FORMAL_1e8b9f3b_seed11`, which belongs
  to candidate 003 and stays evidence-only: not resumed, buffer not reused,
  final checkpoint not used for evaluation.

## Candidate chain today

| Candidate | Hash | State |
| --- | --- | --- |
| 004 | `04c00186` | archived; test pin invalidated by the 2022-10-02 regression case |
| 005 | `5e848e34` | archived; budget re-frozen, audit floor defect still present |
| 006 | `a4725fb3` | withdrawn unrun; pinned an edit to a frozen file, since reverted |
| 007 | `04ff0f8d` | archived unrun; floor fixed, accounting gaps still open |
| 008 | `fb77ed15` | live, unfinalised |

All archives and digests are under `reports/local_da_v8_2026-12-04/`. No frozen
file differs: the 33 sealed v7 sources and 12 pinned v7 tests were re-hashed
against the sealed manifest and match.

## What 008 fixes beyond the budget

| Issue | Fix | Verified by |
| --- | --- | --- |
| A shortfall did not say whether too few episodes ran or their days aborted | `shortfall_cause` in the audit, with `shortfall_block_steps` | `tests/test_audit_run_v8.py` asserts `aborted_days` and `too_few_episodes` cases |
| The best-round metric hid how many days it rested on | `validation_rounds`: per round, days evaluated and days cleared | same test asserts `{round: 7, days: 18, cleared: 13}` |
| The certificate's truthful-quote scope was implicit | `certificate_scope` in the validation payload and in `qualification_report.md` | payload field; report section |
| v7 and v8 budgets read as one series | declared non-comparability in the payload and the training contract | `known_gaps: v7-v8-exposure-not-comparable`; `.claude/rules/training_contract.md` |
| The 21600 floor looked derived | recorded as carried from v7's 900 × 24, declared and frozen, not derived | `.claude/rules/training_contract.md` |
| The probe grid was not stated | 480 probes/day is a screen, not a continuity proof | `qualification_report.md` `NOT_TESTED` |

## Verification

| Item | Verdict | Evidence |
| --- | --- | --- |
| Gate checks, config and manifest hashes | `PASS` | `run_formal_training_v8.py --check` -> all `true`, `contract_violations: []` |
| Budget contract | `PASS` | same check -> `budget_contract_ok: true` |
| Sealed v7 pins untouched | `PASS` | 33 sources + 12 tests re-hashed -> 0 differences |
| Targeted tests for the changed units | `PASS` | `pytest tests/test_audit_run_v8.py tests/test_formal_training_v8.py tests/test_settlement_callgraph.py tests/test_price_certification_v8.py -q` -> 23 passed (anaconda python 3.12.7, not the protocol interpreter) |
| Full default suite under `energy_env` | `NOT_TESTED` | not run for 008; the 007 attempt was stopped by the host for low memory |
| Formal launch refused | `PASS` | `--seed 11 --dry-run` -> exit 2, `formal training is not authorised` |
| Pretraining validation record | `BLOCKED` | requires the full suite to pass |
| Manifest finalised | `BLOCKED` | `--finalize` not run; it is one-shot and reads `all_pass` |

## What remains a decision, not a defect

- The 21600 floor has no statistical derivation. It is frozen as declared, with
  its provenance recorded. Changing it is a protocol change.
- A policy whose own quotes abort qualified days spends rounds without an
  effective step. The audit now names that cause; it does not resolve whether a
  budget ceiling should stop the run or trigger a protocol review.
- The validation metric is defined on cleared days with aborted days carried at
  the worst cleared delta. Coverage is now reported; the rule itself is the
  user's.

## Environment

Evidence is measured under `energy_env` (Python 3.10.20, gurobipy 13.0.1, numpy
1.24.3, torch 2.11.0, pandas 2.3.3, pytest 8.0.0). The PowerShell wrappers use
a bare `python`, which on an unactivated shell resolves to anaconda base (3.12.7,
gurobipy 13.0.2, numpy 1.26.4, torch 2.5.1+cu124). The gate does not check the
interpreter. Flagged, not changed.

## To finish, in order

1. Run the full default suite under `energy_env` when memory is available.
2. `PYTHONPATH=src python tools/make_pretraining_validation_v8.py
   --tests-passed --tests-summary "<measured line>"`; read `all_pass` and the
   component booleans.
3. `--finalize` only on `all_pass: true` and only on explicit instruction.
4. Re-run `--check`; require `status: GO_FORMAL_TRAINING` before any launch.

## NOT_TESTED

- The full suite under the protocol interpreter for this candidate.
- The four 2026-12-03 evidence artifacts, not regenerated; the sources they
  exercise did not change.
- Whether policy quotes abort qualified days; the first seed measures it.

No formal training is authorised by this record.
