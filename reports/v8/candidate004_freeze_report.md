# Candidate 004 freeze record: prepared, not finalised

Superseded on 2026-12-04 by `V8_candidate_008` (`fb77ed15`); see
`candidate006_freeze_report.md`. This record is kept as written, including the
budget blocker it named.

Date: 2026-12-03. Status: **BLOCKED**. The manifest set for
`V8_candidate_004` (config hash `04c00186`) is generated and every gate check
except the pretraining status passes, but the pretraining validation record
cannot be assembled: the per-period day certificate covers 24 of 136 library
days. The manifest is left `PENDING_PRETRAINING_VALIDATION`, not finalised, so
the launcher refuses every seed. The certificate is now **complete**: 136 of
136 days, `per_period_v1`, 480 probes each, zero `INCOMPLETE`, 116 qualified.
The measurement was performed single-process by the user on 2026-12-03/04;
`reports/v8/qualification_certified/progress.json` holds the 11 batch records.
The full statistics and the training-block budget are in
`reports/v8/qualification_report.md`. The remaining blocker is the budget: the
frozen 10-round floor yields at most 19200 effective steps against a 21600
floor, so 12 rounds are required and the budget block needs a re-freeze (new
candidate, new config hash, fresh gate). No launch is authorised yet.

The requested file name was `candidate003_freeze_report.md`. Candidate 003
already exists and must not be overwritten, so the new id is
`V8_candidate_004` and this record is named for it.

## Why a new candidate

The Seed 11 diagnosis produced three remediation items that change pinned
sources, plus one Branch A hole in the acceptance record:

- **P0-2 price certification.** `local_da_price_certification.py` (new) adds a
  model-derived magnitude bound and a two-sided per-period demand probe at the
  gateway and the four storage buses. `clear_window_v8` certifies the committed
  periods and raises `PRICE_UNQUALIFIED_MAGNITUDE` / `PRICE_UNQUALIFIED_STABILITY`
  before any payoff or replay write.
- **P0-3 `DIRECTIONS_FAILED`.** It stays an independent code. On the training
  path the window is re-solved once at the certified gap; a standing failure
  keeps the code. No leg is zeroed by hand.
- **P0-4 audit ledgers.** `audit_run.py` reports the configured budget,
  completed episodes and effective block steps separately, with
  `abort_loss = nominal - effective` and a separate
  `NO_GO_EXECUTION_SHORTFALL` verdict.
- **Branch A.** The acceptance record read a day qualification produced by a
  single-period probe. It now reads a per-period certificate
  (`tools/qualify_days_certified.py` -> `qualification_row` ->
  `certified_qualification`), fails closed on a missing, short or legacy
  artifact, and records the certification version and artifact hashes.

A change to a pinned source is a protocol change, so the live set was archived
and a new candidate generated rather than edited in place.

## Candidate 003 archive

Candidate 003's manifests and the six evidence artifacts the validation reads
were copied byte-for-byte, verified against the live files, and the live
directory then vacated by moving the same files into the archive:

- `reports/local_da_v8_2026-12-03/v8_candidate_003_manifests/` (seven files)
- `reports/local_da_v8_2026-12-03/v8_candidate_003_evidence/` (six files)
- `reports/local_da_v8_2026-12-03/v8_candidate_003_manifests_sha256.txt`

No formal run exists under any v8 hash except
`runs/FORMAL_1e8b9f3b_seed11`, which belongs to candidate 003 and is evidence
only. It is not resumed, its buffer is not reused and its final checkpoint is
not used for policy evaluation.

## What changed

Config diff against candidate 003 (full comparison, not a summary):

| Field | Change |
| --- | --- |
| `formal_training.accepted_candidate` | `V8_candidate_003` -> `V8_candidate_004` |
| `formal_training.code.candidate` | same |
| `formal_training.code.source_sha256` | `audit_run.py` and `local_da_price_certification.py` added; `rl_da_env_v8.py`, `rl_da_env_direct.py`, `formal_training_v8.py` changed |
| `formal_training.code.git.dirty_paths` | provenance only |

No reward, gamma, action box, network width, learning rate, batch size, buffer
capacity, noise, gate, budget or data split moved. The data manifest hash is
unchanged (`62b526fc...`), so the library and split are the candidate 003 ones.

Pinned sources: 51 (was 49). Pinned tests: 18 (was 16); the new pins are
`tests/test_price_certification_v8.py` and
`tests/test_settlement_callgraph.py`, and `tests/test_formal_training_v8.py`
names the new candidate.

## Verification

| Item | Verdict | Evidence |
| --- | --- | --- |
| Source and test hashes match the generated manifest | `PASS` at generation; `FAIL` now (`code_tests_match: false`) | the 2022-10-02 regression test was added to the pinned `tests/test_settlement_callgraph.py` after this set was generated, so the gate reports `NO_GO`. Nothing was finalised or run under this set; the post-certificate candidate re-pins the test together with the re-frozen round budget (see "Protocol decisions") |
| Data integrity, split disjointness, H2 declaration | `PASS` | same check -> `data_payload_matches`, `all_disjoint`, `h2_declared`, `library_counts` true |
| Budget contract | `PASS` | same check -> `budget_contract_ok: true` |
| Full default suite on the remediated tree | `PASS` | `python -m pytest tests/ -v` -> 1778 passed, 59 deselected in 1269.18s (`reports/local_da_v8_2026-12-03/candidate_004_pytest_full.log`) |
| Update path, solver statuses, replay bounds | `PASS` | `check_direct_update_path.py --device cpu` -> 12/12 checks true, 14 days used, 3 aborted, 264 transitions, 9 critic and 4 actor updates |
| Day ledger identity | `PASS` | `check_direct_day_ledger.py` -> 11/11 checks true on `2021-06-04|2025-06-02` |
| Paired-evaluation plumbing | `PASS` | `eval_direct_pairs.py --days 1` -> four arms cleared; deltas are an untrained smoke checkpoint, not a profit |
| Quote diagnostics | `PASS` | one-exposure smoke -> 4 units, 96 records |
| Per-period day certificate, 136 days | `PASS` | 136/136 days, unique, `per_period_v1`, 480 probes, 0 `INCOMPLETE`; 116 qualified (`reports/v8/qualification_report.md`) |
| Training-block budget matches the measured certificate | `FAIL` | 80 qualified training days give 1920 effective steps per round; the frozen 10-round floor yields 19200 < 21600, so the budget needs 12 rounds and a re-freeze |
| Manifest finalised | `BLOCKED` | not run: `--finalize` is one-shot and the record would be a NO_GO caused by an interrupted measurement |
| Formal launch refused | `PASS` | `run_formal_training_v8.py --seed 11 --dry-run` exits 2, `formal training is not authorised` |

## What the partial certificate already showed

Superseded by the full measurement (136 days, 116 qualified) in
`reports/v8/qualification_report.md`; kept as the record of the interim
finding.

Measured days: 24, all `per_period_v1`, 480 probes each (96 periods at the
gateway and four storage buses). 19 of 24 carry a qualified price label; 18
are settlement-qualified.

| Day | Split | 004 price label | 004 settlement-qualified | v7 artifact settlement-qualified |
| --- | --- | --- | --- | --- |
| 2021-07-21 | train | `NONSMOOTH_OR_FAILED` | no | no |
| 2021-09-18 | train | `NONSMOOTH_OR_FAILED` | no | **yes** |
| 2022-06-03 | train | `NONSMOOTH_OR_FAILED` | no | **yes** |
| 2022-11-04 | train | `NONSMOOTH_OR_FAILED` | no | no |
| 2021-12-04 | validation | `NONSMOOTH_OR_FAILED` | no | **yes** |
| 2022-10-02 | holiday | `SMOOTH_PASS` | no (`physical_audit_passed: false`) | no |

Three days that the v7 record admitted as settlement-qualified are rejected by
the per-period certificate: `2021-09-18` and `2022-06-03` in the training
block and `2021-12-04` in validation. `2022-10-02` passes the price
certificate but fails the physical audit, so the certificate does not replace
the existing checks; `2021-07-21` and `2022-11-04` were already rejected by v7.
That is the Branch A hole measured, not inferred: a day whose peak-period
price is bracketed can still have a period whose price is neither smooth nor
bracketed. Of the 17 training-block days in the measured sample, 4 are
unqualified and 2 of those were v7-admitted. The sample spans 2021-06-04 to
2022-11-04 (every sixth library date), so it is not a single-season cluster;
the day certificate still runs at the truthful quote, so the block-level abort
count is not claimed equal to it. The validation record must state the measured
count, and the effective-step floor (`>= 21600`) is what absorbs the loss.

The day certificate is a necessary-condition screen over the whole day at the
truthful quote; a training window clears from its own carried SOC, so the
window-level abort count is not claimed equal to the day-level count.

## Why the measurement stopped

Six certification processes ran concurrently, four days per artifact. The host
stopped all six for low memory after 24 days. They were not restarted. The 24
measured days are persisted under `reports/v8/qualification_parts/part_*` and
are valid certificates; the remaining 112 days are unmeasured.

## Environment

`python 3.10.20`, `gurobipy 13.0.1`, `numpy 1.24.3`, `torch 2.11.0+cpu`,
`pandas 2.3.3`, `requirements.txt` sha256 `60c61c20...`. `gurobi.env` declares
`Threads 6`; `ClearingModel` sets `Threads 2` per solve. CUDA is not available
on this host, so the update-path gate ran on CPU.

## Protocol decisions (user, 2026-12-03)

- The measurement runs **single-process**, in batches, resumable. Two
  concurrent processes are not permitted. A date that times out, crashes or is
  reaped is recorded `INCOMPLETE`; it is never recorded as an unqualified
  certificate.
- The training calendar is **fixed**: an unqualified day is not swapped out and
  the certification threshold is not relaxed. That day produces no effective
  training step, and the effective floor (`>= 21600`) is met by adding
  complete rounds, computed after the full certificate:
  `ceil(21600 / (24 * qualified_train_days))`. The rule is written in
  `reports/v8/execution_accounting_policy.md`.
- Settlement eligibility is the conjunction `price certificate AND physical
  audit AND exact physical audit AND AC replay AND clearing status`. A passing
  price alone is never settlement eligibility; the measured `2022-10-02`
  (price `SMOOTH_PASS`, physical audit failed) is pinned as the regression
  case in `tests/test_settlement_callgraph.py`.
- `V8_candidate_004` stays unfinalised until the certificate is complete, the
  round count is re-frozen and the pretraining validation is assembled.

## To finish

1. Complete the remaining 112 days (`tools/qualify_days_batched.py`); verify
   all 136 dates are present, unique, `per_period_v1`, 480 probes each, with
   zero `INCOMPLETE`.
2. `PYTHONPATH=src python tools/summarize_qualification.py` -> overall,
   per-split, per-month, per-season rates, failure reasons, the train block's
   effective steps and the round count.
3. Write the derived round count and maximum into the config's budget block,
   archive this candidate's set and generate the next candidate (a new id and
   directory: the pinned generator refuses to overwrite an existing set), then
   re-run the gate. That set pins the corrected `test_settlement_callgraph.py`
   and the re-frozen budget in one step.
4. `PYTHONPATH=src python tools/make_pretraining_validation_v8.py --tests-passed --tests-summary "<summary>"`
5. `PYTHONPATH=src python src/make_formal_training_manifests_v8.py --finalize`
6. `PYTHONPATH=src python src/run_formal_training_v8.py --check` must report
   `all_pass: true`, `budget_contract_ok: true`, `status: GO_FORMAL_TRAINING`.

No formal training is authorised by this record.
