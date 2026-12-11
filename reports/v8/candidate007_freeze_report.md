# Candidate 007 freeze record: prepared, not finalised

Superseded on 2026-12-04 by `V8_candidate_008` (`fb77ed15`); see
`candidate008_freeze_report.md`. This record is kept as written.

Date: 2026-12-04. Status: **BLOCKED**, not finalised. `V8_candidate_007`
(config hash `04ff0f8d`) is generated and its gate reports every check `true`
with `contract_violations: []`, but `status` is `null`, so the launcher refuses
every seed. The pretraining validation record is **not written**: the full
default suite under the protocol interpreter was stopped by the host for low
memory before it completed, and the record's test flag requires a measured
pass.

## Why this candidate exists

The 136-day certificate is complete (136/136, `per_period_v1`, 480 probes,
zero `INCOMPLETE`, 116 eligible) and 80 of the 90 training days qualify, so the
21600 effective-step floor needs 12 rounds
(`reports/v8/qualification_report.md`). On 2026-12-04 the user set the budget
at 12–15 rounds. That re-freeze exposed a defect the full suite found:
`audit_run` graded the effective step counter against
`block_steps_per_seed_min`, which the re-freeze moved to 25920, while the
protocol floor stayed 21600. A compliant 12-round pass (23040 effective) would
have been reported `NO_GO_EXECUTION_SHORTFALL`.

The fix declares the floor as `budget.block_steps_effective_floor: 21600`, has
the audit read and report it, and pins its reachability in
`tests/test_formal_training_v8.py`. `tests/test_audit_run_v8.py` now derives
its fixture from the frozen config instead of literals, so a future re-freeze
tests the ledger logic rather than breaking it.

## Candidate history today

| Candidate | Hash | State |
| --- | --- | --- |
| 004 | `04c00186` | archived 2026-12-03/04; test pin invalidated by the 2022-10-02 regression case |
| 005 | `5e848e34` | archived; budget re-frozen to 12–15, but the audit floor defect was still present |
| 006 | `a4725fb3` | **withdrawn unrun**: pinned an edit to `src/training_contract_v7.py`, which the sealed v7 manifest freezes; that edit was reverted |
| 007 | `04ff0f8d` | live, unfinalised |

All three archives and their digests are under
`reports/local_da_v8_2026-12-04/`. `src/training_contract_v7.py` and
`tests/test_training_contract_v7.py` are byte-identical to the sealed v7 pins
(`1a0b6d49`, `72d65814`); all 33 v7 sources and 12 v7 tests were re-hashed
against the sealed manifest and match.

## Budget

| Quantity | Value |
| --- | --- |
| Rounds | 12–15 |
| Episodes per seed | 1080–1350 |
| Nominal block steps per seed | 25920–32400 |
| Declared effective floor | 21600 |
| Worst case at 12 rounds (10 unqualified days × 24 blocks × 12) | 23040 |
| Margin over the floor | 1440 |

## Verification

| Item | Verdict | Evidence |
| --- | --- | --- |
| Gate checks, config and manifest hashes | `PASS` | `run_formal_training_v8.py --check` -> every check `true`, `contract_violations: []`, `accepted_candidate: V8_candidate_007` |
| Budget contract | `PASS` | same check -> `budget_contract_ok: true` |
| Sealed v7 pins untouched | `PASS` | re-hashed 33 sources and 12 tests against the sealed manifest -> 0 differences |
| Targeted tests for the changed units | `PASS` | `pytest tests/test_audit_run_v8.py tests/test_training_contract_v7.py tests/test_formal_training_v8.py tests/test_settlement_callgraph.py tests/test_price_certification_v8.py -q` -> 32 passed (anaconda python 3.12.7, **not** the protocol interpreter) |
| Full default suite under `energy_env` | `BLOCKED` | host stopped the run for low memory; `candidate_007_pytest_energy_env.log` is a partial run |
| Day certificate, 136 days | `PASS` | 136/136 measured, unique, `per_period_v1`, 480 probes, 0 `INCOMPLETE`; 116 qualified |
| Formal launch refused | `PASS` | `run_formal_training_v8.py --seed 11 --dry-run` -> exit 2, `formal training is not authorised`, `status: null` |
| Pretraining validation record | `BLOCKED` | not written: requires the full suite to pass |
| Manifest finalised | `BLOCKED` | not run; `--finalize` is one-shot and reads `all_pass` |

## What the audit now reports

`audit_run` reports `block_steps_effective_floor` beside the budget and grades
the counter against it:

- a 12-round pass with the certificate's worst case (23040) is
  `execution_verdict: PASS`;
- a run below 21600 effective steps is `NO_GO_EXECUTION_SHORTFALL`, still not a
  protocol violation;
- a set whose config omits the field falls back to `block_steps_per_seed_min`,
  which is the pre-re-freeze behaviour and is what the historical v6/v7
  directories get.

## Environment

The protocol evidence is measured under
`C:\Users\26036\.conda\envs\energy_env\python.exe` (Python 3.10.20, gurobipy
13.0.1, numpy 1.24.3, torch 2.11.0, pandas 2.3.3, pytest 8.0.0;
`requirements.txt` sha256 `60c61c20...`). `scripts/launch_seed.ps1` and
`scripts/run_tests.ps1` invoke a bare `python`, which on a shell that has not
activated that environment resolves to the anaconda base interpreter (3.12.7,
gurobipy 13.0.2, numpy 1.26.4, torch 2.5.1+cu124). Nothing in the gate checks
the interpreter, so a launch from an unactivated shell would train under
packages that no certificate, calibration or test result here was measured
with. Flagged, not changed: pinning the interpreter in the wrappers is a
protocol-adjacent decision.

## To finish, in order

1. Run the full default suite under `energy_env` when the host has memory
   available. Nothing else is pending on the code.
2. `PYTHONPATH=src python tools/make_pretraining_validation_v8.py
   --tests-passed --tests-summary "<the measured summary line>"`, then read
   `all_pass` and its component booleans.
3. `--finalize` only on `all_pass: true` and only on explicit instruction; the
   generate/finalize step is one-shot per candidate set.
4. Re-run `--check` and require `status: GO_FORMAL_TRAINING` before any launch.

## NOT_TESTED

- The full suite under the protocol interpreter, for the reason above.
- The four 2026-12-03 evidence artifacts (update path, day ledger, paired
  plumbing, quote diagnostics) were not regenerated. The sources they exercise
  were not changed by this candidate; the validation record cites their
  existing hashes.
- Whether a policy's own quotes abort qualified days. Only a formal seed
  measures that; the effective-step counter and the audit report it.

No formal training is authorised by this record.
