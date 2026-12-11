# Re-freeze v8: the direct trainer's device placement

Protocol `v8`, candidate `V8_candidate_003`, config hash `1e8b9f3b`. This
record supersedes `V8_candidate_002` (`858a0b9d`) as the live manifest; the
authorisation it inherits is `V8_GO_DIRECT.md`, and decision D-015 still
carries M8's critic `FAIL` as the accepted residual risk. The replaced set is
kept byte-for-byte in
`reports/local_da_v8_2026-12-02/v8_candidate_002_manifests/` (digests in
`v8_candidate_002_manifests_sha256.txt`) and its evidence in
`reports/local_da_v8_2026-12-02/v8_candidate_002_evidence/`. No formal run and
no formal round exists under any v8 hash.

## Why

The formal trainer runs on CPU and a single seed holds its own buffer,
networks and solver process, so the launch was bound by the actor and critic
updates rather than the clearing. The user asked for the direct trainer alone
to use CUDA, with no change to the reward, the networks, the learning rates,
the batch size or the exploration parameters.

The pinned `src/rl_da_direct.py` was written for one device: the networks were
created on CPU, `_policy_action` copied observations back with
`.detach().numpy()`, and the replay buffer sampled CPU tensors. Placing the
networks on CUDA therefore required editing a pinned source, which is a
protocol change, so a new candidate set is frozen rather than the live one
edited in place.

## What changed

1. `DirectMATD3Trainer.__init__` takes `device`, resolves it to a
   `torch.device`, and creates the four actor and critic networks on it. The
   optimizers and the target networks are built after the move.
2. The replay buffer is a `_DeviceReplayBuffer` that moves each sampled batch
   to the trainer's device. The buffer's storage stays in host memory; only
   the sampled batch crosses.
3. `_policy_action` and `update` run on the device. `da_quote_map_v8`'s
   `forward_policy_v8` draws its gate coins with `torch.rand` and no
   `device=`, so the Direct path binds `torch.rand` to the device for the
   duration of that call (`_rand_on_device`) instead of copying the frozen map.
4. `train_local_da_direct.py` resolves `cuda:0` when available (CPU
   otherwise), prints the device and its VRAM, passes it to the trainer, and
   records it in `train.log`. The device is a launch property: it is not part
   of the config and not part of the run manifest's frozen values.
5. `tools/check_direct_update_path.py` gained `--device` (default `cpu`) and
   records the device it ran on.
6. The pinned test `tests/test_direct_tensorboard.py`'s trainer factory takes
   the launcher's `device` keyword. The two `V8_candidate_002` assertions in
   `tests/test_formal_training_v8.py` name the new candidate.

No reward, gamma, network width, learning rate, batch size, buffer capacity,
noise, gate, action box or clearing value moved. `formal_training_v8.py`'s
`OVERRIDDEN` set and the config payload are unchanged; the config hash differs
only because it covers the code manifest.

## Verification

`PASS` — real-market update gate on CUDA:
`PYTHONPATH=src python tools/check_direct_update_path.py --device cuda:0` →
12/12 checks true, 12 cleared days, 264 transitions, 9 critic updates, 5 actor
updates, losses and gradients finite, targets moved, replay matches the
cleared day; one day aborted (`2021-07-02`, `CLEAR_UNPROVEN` block 8).
Report `reports/v8/direct_update_gate.json` records `device: cuda:0`. The
aborted-day count differs from the candidate-002 record (one rather than
three) because a day can abort on the per-window solver limit; the gate's
booleans do not depend on which days abort.

`PASS` — day ledger: `PYTHONPATH=src python tools/check_direct_day_ledger.py`
→ 11/11 checks true on `2021-06-04|2025-06-02`, including
`day_ledger_equals_training_return` and `inventory_once_at_last_block`.

`PASS` — pairs plumbing:
`PYTHONPATH=src python tools/eval_direct_pairs.py --checkpoint
runs/SMOKE_direct4_seed71/best --days 1 --output
reports/v8/direct_pairs_plumbing.json` → one cleared day with all four arms
cleared, four aborted. The deltas are those of an untrained smoke checkpoint
and are not a profit measurement.

`PASS` — quote diagnostics:
`PYTHONPATH=src python src/train_local_da_direct.py --seed 71 --exposures 1
--min-rounds 1 --max-rounds 1 --early-stop-patience 1 --run-id
SMOKE_diag_c003_seed71 --train-days 1 --validation-days 1` on `cuda:0`, then
`tools/summarize_quote_diagnostics.py` → 4 units, 96 records.

`PASS` — full default suite on the final tree:
`python -m pytest tests/ -v` → `1765 passed, 59 deselected in 775.07s`, log
at `reports/local_da_v8_2026-12-02/candidate_003_pytest_full.log`.

`PASS` — the record was assembled by
`tools/make_pretraining_validation_v8.py --tests-passed` before `--finalize`,
so `training_readiness_status` was read from a validation produced on these
sources.

## Gate proof

`PYTHONPATH=src python src/run_formal_training_v8.py --check`:

```
data_payload_matches true     code_sources_match true
code_tests_match true         config_hash_matches true
data_manifest_hash_matches true   code_manifest_hash_matches true
budget_contract_ok true       library_counts true
all_disjoint true             legacy_label_declared true
h2_declared true              all_pass true
status: GO_FORMAL_TRAINING    accepted_candidate: V8_candidate_003
config_sha256: 1e8b9f3b...    contract_violations: []
```

`PYTHONPATH=src python src/run_formal_training_v8.py --seed 11 --dry-run`
prints `--split local_da_direct_v8 --seed 11 --exposures 15
--early-stop-patience 3 --min-rounds 10 --max-rounds 15 --max-episodes 1350
--run-id FORMAL_1e8b9f3b_seed11 --seconds 300.0` and exits 0 without creating
a run directory.

## Not in this re-freeze

- **Any formal run.** No seed has been launched; the evidence above is
  pre-training.
- **GPU numerics.** The gate, ledger and smoke run on `cuda:0`; no run compares
  a CUDA seed against the CPU path bit-for-bit, and none is claimed to. The
  frozen seeds will be run on one device per seed.
- **Checkpoint portability.** `checkpoint_loader_v2` loads with
  `map_location="cpu"` and PyTorch casts the optimizer state to the network's
  device on restore, so a CPU checkpoint resumes on CUDA and the reverse; this
  was exercised by a resume probe on both directions and is not stored as a
  report artifact.
- **A populated run directory for `FORMAL_1e8b9f3b_seed11`.** None exists.
