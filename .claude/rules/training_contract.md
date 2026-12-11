# Training contract

Applies to every formal-training launch, resume, re-freeze and audit.

## Manifests

- `reports/v2_cy_jn_2025/formal_training_v8/` is the v8 development protocol
  (config hash `053d2a5f`, `protocol_version: 8`, `V8_candidate_009`). It is
  finalised `GO_FORMAL_TRAINING` as of 2026-12-10; the full default suite
  passed under `energy_env` and the validation record is `all_pass: true`.
  Direct MATD3 on the settled day payoff, reward `settlement_v1` (the day's
  settlement ledger, selection metric `fleet_day_settlement_cny`), action
  `storage_quote_direct_v8` over the rule's `[0, 1500]` CNY/MWh band,
  `gamma = 1.0`, no differential reward, anchor or hinge. The budget is 12-15
  rounds (see the v7/v8 budget paragraph below), re-frozen from the completed
  certificate. Candidate 008 (`fb77ed15`, never finalised or run) is archived
  in `reports/local_da_v8_2026-12-10/v8_candidate_008_manifests/`; candidate 004
  (`04c00186`, never finalised or run) is archived in
  `reports/local_da_v8_2026-12-04/v8_candidate_004_manifests/`; candidate 003
  (`1e8b9f3b`, `GO_FORMAL_TRAINING`, D-015 accepting M8's critic `FAIL`) is
  archived in `reports/local_da_v8_2026-12-03/v8_candidate_003_manifests/` and
  `..._evidence/`, its authorisation record staying
  `reports/audit_remediation_2026-11-15/V8_GO_DIRECT.md`; candidates 001 and
  002 are in `reports/local_da_v8_2026-12-02/v8_candidate_00{1,2}_manifests/`.
- `reports/v2_cy_jn_2025/formal_training_v7/` (`07ab27f7`,
  `protocol_version: 7`, `V7_candidate_009`) is sealed historical and read-only
  as of 2026-12-02; the sealing record is
  `reports/audit_remediation_2026-11-15/SUPERSEDE_V7.md`. Its re-freeze records
  in `reports/audit_remediation_2026-11-15/REFREEZE_V7.md`,
  `REFREEZE_V7_DISJUNCTION.md`, `REFREEZE_V7_BUNDLE.md`,
  `REFREEZE_V7_CONE_TOL.md`, `REFREEZE_V7_006.md`, `REFREEZE_V7_007.md`,
  `REFREEZE_V7_008.md` and `REFREEZE_V7_009.md` remain as written evidence and
  are not edited. Candidates `V7_candidate_004` and `_005` were intermediate
  sets replaced before any record was written; `_006`, `_007` and `_008` were
  superseded and their files are kept in
  `reports/local_da_v7_2026-11-24/v7_candidate_006_manifests/`,
  `reports/local_da_v7_2026-11-24/v7_candidate_007_manifests/` and
  `reports/local_da_v7_2026-11-25/v7_candidate_008_manifests/`. Their manifest
  digests are kept in
  `reports/local_da_v7_2026-11-23/v7_candidate_{004,005,006}_manifest_sha256.txt`,
  `reports/local_da_v7_2026-11-24/v7_candidate_007_manifest_sha256.txt` and
  `reports/local_da_v7_2026-11-25/v7_candidate_008_manifest_sha256.txt`.
- `reports/v2_cy_jn_2025/formal_training_v6/` (`ac0f78d2`) is historical and
  read-only, superseded on the same terms as v5 and older below.
- `reports/v2_cy_jn_2025/formal_training_v5/` (`6e32398b`) is historical and
  read-only, superseded on the same terms as v4 and v3 below.
- `reports/v2_cy_jn_2025/formal_training_v4/` (`7834d0aa`) and
  `reports/v2_cy_jn_2025/formal_training_v3/` (`1b47e0ed`) are historical and
  read-only. Their runs remain frozen evidence. Their source pins are
  superseded: a `src/` path can satisfy only the active set's hash, so
  `--config-dir` against them reports `code_sources_match: false` by design.
- `reports/v2_cy_jn_2025/formal_training_v2/` (`2148a577`) is historical and
  read-only, superseded on the same terms.
- `reports/v2_cy_jn_2025/formal_training_ready/` is `SUPERSEDED_READ_ONLY`
  (`b21a97c1`). It may be read for historical audit with an explicit
  `--config-dir`; it is never the default and never modified.

## Budget invariants

With `train_days = data_manifest.counts.train`:

- `minimum_rounds >= 1`
- `minimum_rounds == exposures_per_day_min`
- `minimum_rounds <= exposures_per_day_max`
- `episodes_per_seed_min == minimum_rounds * train_days`
- `episodes_per_seed_max == exposures_per_day_max * train_days`
- `block_steps_per_seed_min == episodes_per_seed_min * episode.blocks`
- `block_steps_per_seed_max == episodes_per_seed_max * episode.blocks`
- `early_stop_patience >= 1`
- `seeds` is non-empty and has no duplicates
- v8: `block_steps_effective_floor` is declared and
  `1 <= block_steps_effective_floor <= block_steps_per_seed_min`; the nominal
  minimum and the effective floor differ once the certificate makes calendar
  days unqualified, and the audit grades the counter against the floor
- v6: terminal SOC starts and ends at the same value and is applied only in the
  day-end window
- v7 and v8: `terminal_soc.mode: free` with a declared initial value; the
  endpoint is valued by the settlement's inventory term and never pinned

The frozen run for v6 is 10–15 rounds, 530–795 episodes, 12,720–19,080 block
steps per seed. The v7 budget is 10–15 rounds, 900–1350 episodes, 21,600–32,400
block steps per seed over the 90-day training block. The v8 budget is 12–15
rounds, 1080–1350 episodes, 25,920–32,400 nominal block steps per seed against
a declared effective floor of 21,600: the completed certificate qualifies 80 of
the 90 training days, so a pass yields at worst 1920 effective steps and 12
rounds are needed for the floor. Raising the round count again is a protocol
change, not a tuning knob.

21,600 is carried from the v7 exposure minimum (900 episodes × 24 blocks), not
derived: no sample-size or power argument justifies that number against any
other. It is declared and frozen as a protocol constant, and a change to it is a
protocol change on the same terms as the round count.

v8 exposures are not comparable with v7's: 12–15 rounds and 1080–1350 episodes
against 10–15 and 900–1350. No round, episode or step count may be compared
across the two protocols.

## Early stopping

Early stopping is allowed only after `minimum_rounds` completed validation
rounds; a partial round does not satisfy the floor. No run may exceed
`exposures_per_day_max` rounds. The launcher must pass `--min-rounds`,
`--max-rounds`, `--exposures` and `--max-episodes` from the frozen config; a
command that omits any of them is not a formal launch. `--min-rounds` defaults
to 10 and `--max-rounds` defaults to unlimited, so both must be passed
explicitly to be relied on.

A resume restores the stop rule rather than re-reading it: `early_stop_patience`,
`min_rounds` and `max_rounds` are compared against `run_manifest.json` and a
missing or different value refuses the resume. It restarts at the checkpoint's
exact episode, so a partial round keeps its remaining days.

## Seeds and checkpoints

- The v2 runs `FORMAL_2148a577_seed{11,23,37,53}` are read-only: never rerun,
  resume over, rename, migrate or overwrite. Seed 53 failed at episode 28; a
  failed run is still evidence.
- v6 runs get new run ids (`FORMAL_ac0f78d2_seed<N>`) and do not overwrite
  any earlier protocol's runs.
- v7 runs get new run ids (`FORMAL_<config>_seed<N>` under its own config
  hash) on the same terms; no v7 run id may be a v6 one.
- v8 runs get new run ids (`FORMAL_<config>_seed<N>` under its own config
  hash) and do not overwrite any earlier protocol's runs. A v8 run may be
  launched only through `src/run_formal_training_v8.py`, which refuses any
  status other than `GO_FORMAL_TRAINING`.
- A new seed requires a new run directory. A populated run directory is a
  refusal, not a prompt to delete.
- Best and final checkpoints are distinct artifacts. `best` is the highest
  validation worst-case block mean fleet delta G — the cleared-day mean with
  every aborted day carried at that round's own worst cleared delta over the
  full validation block — and `final` is the end of budget or early stop.
- `checkpoint`, replay buffer, `run_manifest.json` and `train.log` are
  evidence. They are never regenerated to make a check pass.

## Enforcement

- `src/training_contract.py` implements the invariants above for v6 and
  `src/training_contract_v7.py` for v7 and v8; `src/run_formal_training.py`
  selects the one the manifest's `protocol_version` names, and
  `src/run_formal_training_v8.py` points the same gate at the v8 directory.
- `src/run_formal_training_v8.py --check` is the gate for the active set; it
  must return `all_pass: true` and `budget_contract_ok: true`, and its
  `status` must be `GO_FORMAL_TRAINING` before a launch.
- `src/run_formal_training.py --check` remains the v7 gate for historical
  audit only; v7 is sealed and is not launched.
- `.claude/hooks/protect_frozen.py` denies Edit/Write on the frozen set. It
  pins the v7 sources and directories; the v8 pins are enforced by the gate,
  not by the hook, until the user directs the hook extension.
- On any violation: stop, report the named violation, and either create a new
  version directory or request an explicit re-freeze. Never edit the frozen
  file to silence the check.
