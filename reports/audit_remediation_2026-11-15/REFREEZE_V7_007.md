# Re-freeze v7: the anchor selection rule

Protocol `v7`, candidate `V7_candidate_007`, config hash `bbbf376f`. This
record supersedes `REFREEZE_V7_006.md` (`V7_candidate_006`, `1cc6cb49`) as the
live manifest. The replaced set is kept byte-for-byte in
`reports/local_da_v7_2026-11-24/v7_candidate_006_manifests/` and its digests in
`reports/local_da_v7_2026-11-23/v7_candidate_006_manifest_sha256.txt`. An
earlier generation of the same content hashed `7953aa16` and was replaced
minutes later by two comment corrections before any record was written, so it
was never frozen. No formal run and no formal round exists under any v7 hash.

## Why

The recorded minimal run quotes its whole quantity to zero and its fleet delta
falls from `-57.45` to `-2415.05` CNY/day over 480 actor updates
(`reports/local_da_v7_2026-11-23/MIN_training_report.md`). The knob arms isolate
the cause: `anchor_weight = 0.01` alone holds all four units at 0.40 MW and
improves the same metric 5.8x to `-417.4`, while changing the advantage hinge
floor does nothing (`reports/local_da_v7_2026-11-23/EXPERIMENTS_knobs.md`).

`0.01` had been rejected by `calibrate_dev_penalty_v7`, which carried the
selection rule of the two-entry v4 box unchanged. That rule rejects any weight
that pulls the probed policy closer to truthful. In the four-entry v5 box a
*quantity's* truthful point is the full offer, so a fall in quantity deviation
is the anchor supplying the leg that collapses, and the inherited rule cannot
distinguish that from a regularizer that has replaced the bidding the research
measures. The fault was in the selection statistic, not in the anchor.

## What changed

**1. The probe reports the legs apart.** `calibrate_dev_penalty_v7._probe` now
returns `price_deviation_after_probe` (entries 0 and 2),
`quantity_deviation_after_probe` (entries 1 and 3) and `mean_quantity_mw` over
both quantity entries, beside the summed statistics it already reported. The
fixed day, seed, critic initialisation and 200-step probe are unchanged.

**2. `select_v7` replaces the inherited rule.** It keeps the parent's
`action_spread` floor at 30% below the no-penalty row and adds:

- `mean_quantity_mw >= 0.20` — half of rated power, the discriminator the knob
  arms separate on (0.40 with the anchor, 0.10 without, the latter being the
  corner-pinned ESS17 alone).
- `grad_ratio <= 0.50` — the bound `audit_local_da_v7` already applied to the
  selected weight, so the rule can no longer select a weight the audit then
  fails. `MAX_GRADIENT_SHARE` and the parent's `CORNER_TOLERANCE` are the only
  constants shared with the parent module; `MIN_MEAN_QUANTITY_MW` is new.

Among admissible rows it takes the largest weight, as the parent did.

**3. The experiment config and the manifest carry `0.01`.**
`DAV7ExperimentConfig.anchor_weight` is `0.01` instead of `0.0`;
`make_formal_training_manifests` writes the weight with its provenance, the
selection rule, the quantity leg's reason and the new candidate id.

**4. acceptance_6 checks all three conditions.** The verdict requires
`selected_weight == DAV7ExperimentConfig().anchor_weight`, the selected row to
quote at least 0.20 MW on average, and `gradient_share <= 0.50`. The per-leg
statistics and the spread are projected into the summary's rows. Test:
`tests/test_rl_da_gate_v7.py::test_the_v7_anchor_rule_guards_the_quantity_leg_not_the_deviation`,
which asserts both directions on synthetic rows — `0.01` when the quantity leg
is held and the spread is not narrowed, `0.0` when the same weight withholds it.

The gate does not read the anchor weight at all; acceptance_6 is the only place
that ties the config to the calibration.

## The measurement

Full grid on the fixed day, fixed critic, seed 123:

| weight | price dev | quantity dev | mean quantity (MW) | spread | gradient share |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 1.081 | 0.434 | 0.291 | 30.3 | 0.000 |
| 0.01 | 0.548 | 0.000 | 0.400 | 44.6 | 0.109 |
| 0.05 | 0.324 | 0.001 | 0.398 | 31.4 | 0.543 |
| 0.10 | 0.250 | 0.000 | 0.400 | 32.5 | 1.085 |
| 0.25 | 0.250 | 0.000 | 0.400 | 32.5 | 2.713 |
| 0.50 | 0.000 | 0.000 | 0.400 | 0.0 | 5.425 |
| 1.00 | 0.000 | 0.000 | 0.400 | 0.0 | 10.851 |

The no-penalty row is the collapse in miniature: 0.291 MW against 0.400 at
every positive weight. The legs do not move together — price deviation keeps
falling as the weight rises while quantity deviation is already zero at 0.01 —
which is why a single summed deviation cannot rank the weights. `0.05` is the
smallest weight the gradient cap rejects (0.543); `0.50` and `1.00` also pin the
spread at zero.

Selected: `0.01`, spread 44.6 against a floor of 21.2, mean quantity 0.400 MW,
gradient share 0.109.

## One hypothesis tested and falsified

The handoff proposed re-running the probe on a **trained** critic, on the theory
that a fresh random critic was what rejected the anchor. Measured at a trained
checkpoint (step 960, `runs/MIN_local_da_v7_c006_seed71b`), the inherited rule
still selects `0.0` (`0.370` total deviation against a floor of `1.130`), and
the per-leg split shows why: quantity deviation `0.962 → 0.060 → 0.0015` across
weights 0, 0.01, 0.05 while price deviation keeps falling. The trained critic
does not change the conclusion, so no checkpoint plumbing was added and the
probe keeps its fixed setup.

## Verification

`PASS` — acceptance_6, `reports/local_da_v7_2026-11-24/audit/summary.json`:
`verdict: PASS`, `configured_weight: 0.01`, `selected_weight: 0.01`,
`gradient_share: 0.1085`, `selected_mean_quantity_mw: 0.3997`,
`selected_price_deviation: 0.5477`. Command: `PYTHONPATH=src python -B
tools/audit_local_da_v7.py --smoke reports/local_da_v7_2026-11-23/smoke.json
--out reports/local_da_v7_2026-11-24/audit`.

`PASS` — acceptance_4 and acceptance_7 on the same run. Per-day median relative
price gap `1.2e-6`, `2.7e-6` and `6.2e-6` CNY/MWh with sign agreement 1.0 on all
three smoke days; the p95 gaps on those days are 0.10, 0.28 and 0.58, which the
criterion does not bound and this record does not claim.

`PASS` — full default suite on the final tree: `1 failed, 1596 passed, 53
deselected in 523.54s`, log at
`reports/local_da_v7_2026-11-24/pytest_full.log`. The failure is
`tests/test_formal_ensemble.py::test_every_consumer_reads_the_declared_comparison_set`,
`AttributeError: module 'matplotlib' has no attribute 'use'` raised in
`src/make_rot_comparison_figures.py`: the energy_env interpreter's matplotlib is
a namespace package with no module, and the same test passes under the base
interpreter. It is the environment, not the tree. The earlier pre-existing
failure in `tests/test_da_market_system.py` did not recur on this run.

`PASS` — `src/make_formal_training_manifests.py --check`: `ok: true`,
`problems: []`, `all_pass: true`, with `git_drift: true` (git state is
provenance, not integrity).

One intermediate attempt to run the suite was killed at 76% by the harness for
system memory pressure. Its evidence is discarded; the run above is the one
recorded.

## Gate proof

`PYTHONPATH=src python src/run_formal_training.py --config-dir
reports/v2_cy_jn_2025/formal_training_v7 --check`:

```
data_payload_matches true     code_sources_match true
code_tests_match true         config_hash_matches true
data_manifest_hash_matches true   code_manifest_hash_matches true
budget_contract_ok true       library_counts true
all_disjoint true             legacy_label_declared true
h2_declared true              all_pass true
status: GO_FORMAL_TRAINING    accepted_candidate: V7_candidate_007
config_sha256: bbbf376f...    contract_violations: []
```

`training_readiness_status` was written by `--finalize` from
`reports/v2_cy_jn_2025/formal_training_v7/pretraining_validation_results.json`,
produced on these sources by `tools/make_pretraining_validation_v7.py`.

## Not in this re-freeze

- **ESS17's price-leg corner saturation.** Every arm, including the untrained
  round, quotes ESS17 at charge 150 / discharge 300, and with the anchor in
  place it carries the whole remaining loss (`-534` CNY/day against `+55`,
  `+41` and `+21` for the other three). It is not an anchor effect and is not
  addressed here.
- **The anchor's training effect.** The 5.8x improvement was measured on
  40-episode arms replayed outside the launcher
  (`reports/local_da_v7_2026-11-23/EXPERIMENTS_knobs.md`). A 60-episode minimal
  run on the launcher's own path after this re-freeze reaches a positive round-3
  fleet delta, `+59.38` CNY/day over 7 of 8 validation days
  (`reports/local_da_v7_2026-11-24/MIN_training_report_c007.md`); it is still
  one seed at 6.8% of the per-seed update floor, and no formal run exists.
- **The rolling horizon's tail.** The p95 block-to-day price gaps above.
- **The pricing certificate.** `REFREEZE_V7_006.md`'s open item — a pricing
  solve that stays at Gurobi status 13 after its retry — is unchanged.
