# Seal protocol v7 and name v8 the active development protocol

Date: 2026-12-02. Decision source: user instruction ("seal v7, use v8 as the
primary protocol"), resolved to governance-level promotion rather than a
formal v8 launch.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## Decision

- Protocol v7 (`07ab27f7`, `protocol_version: 7`, `V7_candidate_009`) is
  sealed as historical and read-only. No new v7 run is launched. Its
  `GO_FORMAL_TRAINING` record and all of its artifacts remain in place as
  written evidence and are not edited.
- Protocol v8 (`302fd4c3`, `protocol_version: 8`, `V8_candidate_001`) is the
  active development protocol. It stays `PENDING_PRETRAINING_VALIDATION`:
  there is no `pretraining_validation_results.json`, its
  `training_readiness_status` is null, and its gate returns `status: null`.
  It is therefore **not authorised** for a formal launch.
- The v8 sources and manifests are not added to the frozen set while the
  candidate is PENDING. The frozen set remains the sealed v7 pins, the
  manifest directories, and every `runs/` and `snapshots/` formal tree.

## What was read

| Item | Evidence | Verdict |
| --- | --- | --- |
| v8 status | `reports/v2_cy_jn_2025/formal_training_v8/formal_training_manifest.json`: `status: PENDING_PRETRAINING_VALIDATION`, `training_readiness_status: null`, `accepted_candidate: V8_candidate_001` | `PASS` |
| v8 gate | `PYTHONPATH=src python src/run_formal_training_v8.py --check`: `all_pass: true`, `budget_contract_ok: true`, `status: null`, `contract_violations: []` | `PASS` (structural only) |
| v8 validation record | no `pretraining_validation_results.json` under `reports/v2_cy_jn_2025/formal_training_v8/` | `FAIL` for authorisation |
| v8 launch refusal | `src/run_formal_training.py` returns exit 2 when `status != GO_FORMAL_TRAINING`; `src/run_formal_training_v8.py` calls the same path | `PASS` (code path) |
| v7 gate | `PYTHONPATH=src python src/run_formal_training.py --check`: `all_pass: true`, `status: GO_FORMAL_TRAINING` | `PASS` (historical record) |
| v7 frozen guard | an `Edit` payload for `src/rl_da_gate_v7.py` is denied by `.claude/hooks/protect_frozen.py` | `PASS` |
| v8 frozen guard | the same hook returns no decision for `src/rl_da_gate_v8.py` and `reports/v2_cy_jn_2025/formal_training_v8/` | `PASS` (intentionally not frozen) |

## What changed

- `.claude/rules/training_contract.md`: the manifest section names v8 as the
  active development set and v7 as sealed; the budget invariants cover v7 and
  v8; the v8 gate and its refusal of a null status are stated.
- `CLAUDE.md`: the active manifest, frozen set, launch gate, and current state
  follow the same split.
- `.claude/rules/data_governance.md`: the active split is 90/18/18/10; H2 is
  opened for price-date adaptation only (`h2_opened: true`, 40 dates), not for
  a joint source-load generalisation claim.
- `.claude/rules/model_constraints.md`: the active interfaces are `v7_12d`,
  `storage_quote_v5` for v7 and `storage_quote_v8` for v8; the v7/v8 clearing
  engine is the exact MIP dispatch with conditional pricing; terminal SOC is
  free, not pinned.
- `docs/project_context/09_CURRENT_STATE.md`: a 2026-12-02 status note marks
  the body as a v4 snapshot.
- `docs/project_context/10_DECISION_LOG.md`: D-014 records this decision.
- `.claude/hooks/protect_frozen.py`: the sealed protocol remains v7; the
  archived candidate 008 manifest directory is added so
  `runs/FORMAL_c7fe0c8a_seed11` stays frozen. v8 remains unprotected while
  PENDING.

## What did not change

- No file under `reports/v2_cy_jn_2025/formal_training_v7/` was edited.
- No v7 run, snapshot, checkpoint or log was moved, renamed or rewritten.
- The v7 `GO_FORMAL_TRAINING` record stands as a historical record; it is not
  a current authorisation for this project state.

## Open items

- v8 pretraining validation does not exist. The critic gate in
  `reports/v8/M8_phase4b_acceptance.md` reports `BLOCKED`; a v8 finalize is
  not requested.
- The M1 decisions Q-D1 to Q-D8 and Q-E1 remain open in the repository record.
- The v8 sources and manifest set are untracked in git at the time of this
  record; durability depends on the working tree until they are committed.
- `runs/FORMAL_c7fe0c8a_seed11` is an interrupted formal launch under the v7
  candidate 008 hash. Its `stopped` field is null and its best round is -1. It
  is left in place as evidence; the frozen guard now names it through the
  archived candidate 008 manifest directory.
