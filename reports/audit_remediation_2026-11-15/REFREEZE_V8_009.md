# Re-freeze record: `V8_candidate_009`

Date: 2026-12-10. Config hash
`053d2a5f2cff6f026a9b4380c3e820a023e5f2be27b57d419fe377dc80fa6547`.
Status after finalize: `GO_FORMAL_TRAINING`; every gate check `true`,
`contract_violations: []`.

## What it supersedes

`V8_candidate_008` (`fb77ed15`), generated 2026-12-04, never finalised and
never run. Archived byte-for-byte in
`reports/local_da_v8_2026-12-10/v8_candidate_008_manifests/` with the digests
in `reports/local_da_v8_2026-12-10/v8_candidate_008_manifests_sha256.txt`.
No sealed file is touched.

## Why a re-freeze

Candidate 008 pinned a tree that no longer exists: three of its sources
(`rl_da_env_v8.py`, `rl_da_env_direct.py`, `local_da_settlement_v8.py`) were
dirty when it was generated and were later restored, and four others
(`rl_da_direct.py`, `train_local_da_direct.py`, `audit_run.py`,
`tests/test_direct_tensorboard.py`) carry the settlement_v1 work made after it.
The gate therefore reported `code_sources_match: false` and
`code_tests_match: false`.

The substantive change is the training reward: the direct trainer now writes
the v8 settlement ledger's per-block decomposition (`settlement_v1`,
selection metric `fleet_day_settlement_cny`) instead of the raw-LMP payoff.
The frozen v8 config already declares the reward as the settled day payoff, so
this aligns the code with the declared protocol; the candidate id changes
because a reward definition is an interface, not an implementation detail.
TensorBoard monitoring and the audit's shortfall/coverage fields ride along.

## What changed against candidate 008

| Field / file | Change |
| --- | --- |
| `accepted_candidate` / code candidate | `V8_candidate_008` -> `V8_candidate_009` |
| `src/rl_da_direct.py` | reward is `env.block_settlement`; `reward_version: settlement_v1`; device-aware replay buffer |
| `src/train_local_da_direct.py` | metric `fleet_day_settlement_cny`; settlement-ledger columns; TensorBoard |
| `src/rl_da_env_v8.py`, `src/rl_da_env_direct.py` | restores the state candidate 008 pinned, no further change |
| `src/local_da_settlement_v8.py` | restores the state candidate 008 pinned, no further change |
| `src/audit_run.py` | shortfall attribution and per-round validation coverage |
| `tests/` | the five pinned tests that exercise the above |

Budget, gamma, action box, observation, data and split are unchanged. The data
manifest hash is unchanged (`62b526fc...`).

## Verification

| Item | Verdict | Evidence |
| --- | --- | --- |
| Gate checks | `PASS` | `run_formal_training_v8.py --check` -> all `true`, `status: GO_FORMAL_TRAINING`, `contract_violations: []` |
| Budget contract | `PASS` | same check -> `budget_contract_ok: true` |
| Full default suite under the protocol interpreter | `PASS` | `pytest tests/ -q` -> `1785 passed, 59 deselected in 1170.55s` (energy_env, Python 3.10.20) |
| Pretraining validation record | `PASS` | `tools/make_pretraining_validation_v8.py --tests-passed ...` -> `all_pass: true` |
| Settlement ledger identity | `PASS` | `reports/v8/direct_day_ledger.json` (2026-12-09, `settlement_v1`) |
| Launch command | `PASS` | `--seed 11 --dry-run` -> `FORMAL_053d2a5f_seed11`, 12-15 rounds, 1080-1350 episodes |
| No run exists under this hash | `PASS` | no `runs/FORMAL_053d2a5f_seed*` directory |

## NOT_TESTED

- Three pretraining artifacts predate the reward change:
  `direct_update_gate.json`, `direct_pairs_plumbing.json` and
  `quote_diagnostics_smoke.json` are dated 2026-12-03. Their booleans are
  carried evidence, not a measurement of the settlement_v1 reward; the day
  ledger and the M12 trial measure the identity. Recorded as
  `pretraining-artifacts-partial-settlement-v1` in the validation payload.
- The formal run itself. This record authorises a launch; it is not one.
- The certificate covers the truthful quote only; whether a policy's own quotes
  clear qualified days is what the first seed's abort counters measure.

The carry-over gaps of candidate 008 (`critic-quote-stability`,
`settlement-qualification-above-600`, `profit-space`, `kpi-equality`,
`learned-policy-diagnostics`, `formal-run`, `certificate-truthful-quote-only`,
`v7-v8-exposure-not-comparable`) remain in the validation payload unchanged.
