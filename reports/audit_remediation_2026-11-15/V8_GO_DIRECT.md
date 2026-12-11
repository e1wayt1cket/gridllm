# Authorise formal training: v8 direct MATD3

Date: 2026-12-02. Decision source: user instruction ("authorise v8 formal
training"), resolved by the user's choice to change the protocol to direct
MATD3 rather than finalise the gate-trainer candidate.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## Decision

- The v8 protocol is **direct MATD3 on the settled day payoff**
  (`V8_candidate_002`, config hash `858a0b9d`, `protocol_version: 8`). The
  gate trainer's differential reward, fixed-375 reference clear, anchor and
  advantage hinge are removed. The actor and the twin critics see one signal:
  the day's own settled payoff.
- The interface changes: action `storage_quote_direct_v8` executes the rule's
  declared `[0, 1500]` CNY/MWh price band; observation `v7_12d`; reward `B`
  with `gamma = 1.0`; `fixed_scale = 100`.
- Formal training is **authorised** once this record and the finalised
  manifest make the gate return `GO_FORMAL_TRAINING`. Authorisation is not a
  launch; no run directory is created by this decision.
- `V8_candidate_001` (the gate trainer) is superseded before any formal run.
  Its manifest set is archived byte-for-byte in
  `reports/local_da_v8_2026-12-02/v8_candidate_001_manifests/`.

## Evidence

| Item | Evidence | Verdict |
| --- | --- | --- |
| Full default test suite | `reports/local_da_v8_2026-12-02/pytest_full_direct.log`: `1765 passed, 59 deselected, 4 warnings in 923.88s`, `EXIT=0` | `PASS` |
| Pretraining validation record | `tools/make_pretraining_validation_v8.py --tests-passed`: `all_pass: true`, `status: GO_FORMAL_TRAINING`, `failed: []` | `PASS` |
| v8 gate after finalize | `PYTHONPATH=src python src/run_formal_training_v8.py --check`: every check true, `status: GO_FORMAL_TRAINING`, `accepted_candidate: V8_candidate_002`, `config_sha256: 858a0b9d…`, `contract_violations: []` | `PASS` |
| Launch acceptance | `run_formal_training_v8.py --seed 11 --dry-run`: exit 0, prints `train_local_da_direct.py --split local_da_direct_v8 … --run-id FORMAL_858a0b9d_seed11`; no run directory created | `PASS` |
| Direct update path | `reports/v8/direct_update_gate.json`: 12 checks true, 14 real days, finite losses and gradients, replay equals cleared | `PASS` |
| Day ledger | `reports/v8/direct_day_ledger.json`: 11 checks true, day total error `6.8e-6` CNY | `PASS` |
| Quote diagnostics | `reports/v8/quote_diagnostics_smoke.json`: 4 units, 96 records | `PASS` (wiring only) |
| Paired evaluator plumbing | `reports/v8/direct_pairs_plumbing.json`: all four arms cleared on the smoke day | `PASS` (plumbing only) |
| Clearing qualification inheritance | the six shared clearing sources are byte-identical between the v7 and v8 code manifests; the v7 136-day qualification and its six declared cone exceptions re-read clean | `PASS` |
| Critic quote stability | `reports/v8/M8_phase4b_acceptance.md` section 2.2 | `FAIL`, accepted by the user (D-015) |
| Settlement qualification above 600 CNY/MWh | no measurement; the v8 band is `[0, 1500]` | `NOT_TESTED` |
| Profit space | no run measures direct MATD3 against the baselines | `NOT_TESTED` |
| v7 gate after the change | `run_formal_training.py --check`: `all_pass: true`, `GO_FORMAL_TRAINING` | `PASS` (historical) |

## What changed

- `src/formal_training_v8.py`: candidate `V8_candidate_002`, experiment
  `FORMAL_LOCAL_DA_V8_DIRECT`, trainer `src/train_local_da_direct.py`, the
  direct action block, `reward_mode B`, `gamma 1.0`, anchor and hinge off,
  the direct optimizer and target values, and the direct sources and tests in
  the code manifest.
- `src/make_formal_training_manifests_v8.py`: the Phase 4c calibration flag is
  gone; the direct protocol has no anchor weight.
- `tests/test_formal_training_v8.py`: pinned to the direct candidate, action
  and reward fields.
- `tools/make_pretraining_validation_v8.py`: builds the v8 record from the
  gate, the direct pre-training artifacts, the inherited qualification and the
  test suite; known gaps stay in the record.
- `reports/v2_cy_jn_2025/formal_training_v8/`: regenerated manifests,
  `pretraining_validation_results.json`, and a `training_readiness.md` note.
- `docs/project_context/10_DECISION_LOG.md`: D-015.
- `.claude/rules/training_contract.md`, `.claude/rules/model_constraints.md`,
  `CLAUDE.md`, `docs/project_context/09_CURRENT_STATE.md`: the active protocol
  is v8 direct and authorised.

## What did not change

- No v7 file, run, snapshot or manifest was edited or moved.
- The frozen-path hook still pins the v7 sources and directories; it was not
  extended to v8 because that is a separate governance step the user has not
  directed. The v8 code manifest is enforced by the gate: editing a pinned v8
  source makes `code_sources_match` false and the gate `NO_GO`.
- The M8 critic finding is not reclassified as a pass. It stays `FAIL` and is
  recorded as an accepted residual risk.

## Open items

- The pre-launch question the M8 finding still asks: whether a direct-payoff
  critic separates a small quote effect from its own TD residual. The first
  formal seed's quote diagnostics answer what happened, not whether the
  critic was stable in advance.
- Quotes above 600 CNY/MWh are outside the measured qualification band.
- M1's Q-D1 to Q-E1 remain the mechanism decisions that would create headroom.
- The v8 sources are pinned by the manifest but not protected by the edit-time
  hook until the user directs that change.
