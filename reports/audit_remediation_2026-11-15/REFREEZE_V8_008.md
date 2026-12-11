# Re-freeze record: `V8_candidate_008`

Date: 2026-12-04. Config hash
`fb77ed154813e1ac2c1b9783c36a590234c97aa3fee425b38475db7e92a51f5a`.
Status at generation: `PENDING_PRETRAINING_VALIDATION` (every gate check `true`,
`contract_violations: []`, `status: null`).

## What it supersedes

`V8_candidate_007` (`04ff0f8d`), generated and never finalised, never run.
Archived byte-for-byte in
`reports/local_da_v8_2026-12-04/v8_candidate_007_manifests/` with the digests in
`reports/local_da_v8_2026-12-04/v8_candidate_007_manifests_sha256.txt`. The 004,
005 and 006 archives are unchanged. No frozen file is touched: the tree's 33
sealed v7 sources and 12 pinned v7 tests were re-hashed and match.

## Why a re-freeze

007 fixed the audit's effective floor but left five defects of accounting and
scope either unstated or unattributed. This candidate makes each one a measured
or declared field, without changing a verdict code or a budget number:

1. **A shortfall did not say why.** `audit_run` now reports
   `shortfall_cause`: `too_few_episodes` when the completed episodes could not
   reach the floor at all, `aborted_days` when they could and the days' aborts
   consumed the margin, `no_shortfall` otherwise. The second is a property of
   the policy's quotes, not of the round budget.
2. **The best-round metric did not report its coverage.** `validation_rounds`
   gives, per round, the days evaluated and the days that cleared, because the
   metric is defined on cleared days with the aborted ones carried at the
   round's worst cleared delta.
3. **The certificate's scope was implicit.** The pretraining payload now carries
   `certificate_scope`: measured at the truthful quote, over 96 periods at the
   gateway and four storage buses, not a statement about a policy's own quotes,
   and a grid rather than a continuity proof.
4. **v7 and v8 budgets were presented as one series.** Both the payload
   (`known_gaps: v7-v8-exposure-not-comparable`) and
   `.claude/rules/training_contract.md` state that 12–15 rounds / 1080–1350
   episodes is not comparable with 10–15 / 900–1350.
5. **The 21600 floor looked derived.** The rule now records that it is carried
   from the v7 exposure minimum (900 episodes × 24 blocks), declared and frozen
   as a protocol constant with no statistical derivation, and that changing it
   is a protocol change.

## What changed against candidate 007

| Field / file | Change |
| --- | --- |
| `accepted_candidate` / code candidate | `V8_candidate_007` -> `V8_candidate_008` |
| `src/audit_run.py` | `shortfall_cause`, `shortfall_block_steps`, `validation_rounds` (additive; no verdict changes) |
| `tests/test_audit_run_v8.py` | asserts the cause for an abort shortfall and for a short episode run, and the per-round coverage |
| `tools/make_pretraining_validation_v8.py` | `certificate_scope`; two `known_gaps` entries |
| `.claude/rules/training_contract.md` | the floor's provenance and the v7/v8 non-comparability |
| `reports/v8/execution_accounting_policy.md` | the shortfall-attribution rule |
| `reports/v8/qualification_report.md` | probe-grid sampling limit under `NOT_TESTED` |

Budget, reward, gamma, action, observation, optimizer, data and split are
unchanged. The data manifest hash is unchanged (`62b526fc...`).

## Verification

- `run_formal_training_v8.py --check` -> `accepted_candidate: V8_candidate_008`,
  every check `true`, `contract_violations: []`, `status: null`.
- `pytest tests/test_audit_run_v8.py tests/test_formal_training_v8.py
  tests/test_settlement_callgraph.py tests/test_price_certification_v8.py -q`
  -> 23 passed (anaconda python 3.12.7, not the protocol interpreter).
- Full default suite under `energy_env`: **not run for this candidate yet**;
  the previous attempt was stopped by the host for low memory.

A launch is still refused. No run exists under this candidate's config hash.
