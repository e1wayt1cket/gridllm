# Re-freeze v7: the actor's advantage threshold and its gate anchor

Protocol `v7`, candidate `V7_candidate_009`, config hash `07ab27f7`. This
record supersedes `REFREEZE_V7_008.md` (`V7_candidate_008`, `c7fe0c8a`) as the
live manifest. The replaced set is kept byte-for-byte in
`reports/local_da_v7_2026-11-25/v7_candidate_008_manifests/` and its digests in
`reports/local_da_v7_2026-11-25/v7_candidate_008_manifest_sha256.txt`. No
formal run and no formal round exists under any v7 hash.

## Why

The 40-episode minimal run under candidate 008
(`runs/MIN_local_da_v7_c008_seed71`) recorded two validation rounds, and every
cleared day of the second was negative:

| round | cleared | mean fleet delta | worst-case block mean |
| --- | --- | --- | --- |
| 1 | 7/8 | -57.4 | -90.9 |
| 2 | 8/8 | -417.4 | -417.4 |

A forced-truthful control on the same eight validation days scores exactly
`0.0` on every one of them. The accounting is therefore sound and the truthful
declaration is the payoff optimum this market offers; the negative rounds are
the trainer moving the policy *away* from that optimum. Two properties of the
actor update did it.

**The critic's twin gap is not evidence of confidence.** The advantage hinge
floored its threshold at `twin_gap_weight * |Q1 - Q2|`. A twin pair that shares
its data, initialisation and target network agrees on its own lag, so on a
settling critic the gap reports the bootstrap error rather than the difference
being learned. Measured on a training batch, that gap sat below the critics'
own TD residual for every agent — residual `0.099` to `0.175`, 17% to 50% of
its target — and the sign of the resulting advantage disagreed with the
settlement delta of the same blocks. The actor was following a signal that was
both small and wrong.

**The quote anchor could not recover the policy once the price legs
saturated.** The anchor is pulled through the quote map, whose derivative falls
as `|z|^-3`; a unit whose price logits sit at the map's bound feels a gradient
some four orders of magnitude weaker there than mid-box. The observed end state
was ESS17 at the `150 / 300` corner and ESS9 charging `0.000 MWh` for the whole
day, which is the collapse `REFREEZE_V7_007`'s anchor record describes, reached
again through a different route: the anchor was present and simply had no
gradient left to pull with.

## What changed

1. `rl_da_gate_v7.DAGateTrainerV7._advantage_threshold`. The hinge floor is
   `max(advantage_hinge_delta, that agent's critic TD residual on the same
   batch)`. An unsettled critic can no longer hand the actor an advantage the
   critic's own error dwarfs.
2. `rl_da_gate_v7.DAGateTrainerV7._gate_anchor`. The anchor gains the sum of a
   unit's squared gate probabilities beside its quote deviation. It is exactly
   zero at the closed gate and its gradient is bounded, so the route back to
   the truthful declaration survives a saturated price leg.
3. `calibrate_dev_penalty_v7._joint_econ_and_anchor` measures both terms
   through the trainer's own helpers, and its anchor row carries the gate term
   the trainer now applies. The probe has no batch, so it reads the hinge at
   its declared floor; a residual can only suppress that term further, which
   makes the reported share a lower bound on the trained one.
4. The pinned tests carry both: the gate anchor is zero at the closed gate and
   still reaches a saturated leg, and the hinge floor is the larger of the
   declared delta and the residual.

## The measurement

Same seeds, same 20 training days, same 8 validation days, same 40-episode
budget, so the two runs are matched:

| candidate | round | cleared | mean fleet delta | worst-case block mean |
| --- | --- | --- | --- | --- |
| 008 | 1 | 7/8 | -57.4 | -90.9 |
| 008 | 2 | 8/8 | -417.4 | -417.4 |
| 009 | 1 | 7/8 | -57.4 | -90.9 |
| 009 | 2 | 8/8 | **0.0** | 0.0 |

Round 1 is identical between the candidates because no update has been applied
before it. The divergence is round 2, where the fixed terms first act.

Replaying the candidate-009 `final` checkpoint over the first three validation
days, all 24 blocks: every unit of the fleet emits `[0, 0.4, 0, 0.4]` — the
truthful declaration — with a gate-open fraction of `0.00` on both legs. The
policy converged to the truthful point and closed both gates; it did not find a
profitable deviation, because there is none to find.

The re-run audit (`reports/local_da_v7_2026-11-25/audit/summary.json`) confirms
the weight still selects at `0.01`: the anchor now claims `0.248` of the
economic term's gradient against the previous `0.109` — the gate term is the
increase — still inside the `0.50` cap, while `0.05` claims `1.24` and every
larger weight pins the quote spread at zero.

## What this does not buy

The market settles both legs at the bus LMP and quotes enter the clearing
objective only, so the truthful declaration is optimal and the achievable
`delta` is `0`. Round 2's `0.0` is that ceiling, not a gain. A formal run
under this protocol can at best reproduce it, and the reason a fit is worth
having is that the trainer no longer destroys value on the way there.

## Verification

`PASS` — full default suite on the final tree:
`PYTHONPATH=src python -m pytest tests/ -q` →
`1600 passed, 53 deselected in 1103.18s`, log at
`reports/local_da_v7_2026-11-25/pytest_full_009.log`. The `matplotlib.use`
failure recorded in `REFREEZE_V7_008.md` did not reproduce under the
interpreter this run used.

`PASS` — audit on the changed sources:
`PYTHONPATH=src python tools/audit_local_da_v7.py --smoke
reports/local_da_v7_2026-11-23/smoke.json --out
reports/local_da_v7_2026-11-25/audit` → `acceptance_4 PASS`,
`acceptance_6 PASS`, `acceptance_7 PASS`, `acceptance_8` dropping no day.
Summary at `reports/local_da_v7_2026-11-25/audit/summary.json`.

`PASS` — the minimal run above:
`runs/MIN_local_da_v7_c009_seed71` (`train.log`, `eval_history.json`,
`run_manifest.json`), 40 episodes, `stop_reason: max_rounds`.

`PASS` — gate after `--finalize` (see Gate proof).

## Gate proof

`PYTHONPATH=src python src/run_formal_training.py --check`:

```
data_payload_matches true     code_sources_match true
code_tests_match true         config_hash_matches true
data_manifest_hash_matches true   code_manifest_hash_matches true
budget_contract_ok true       library_counts true
all_disjoint true             legacy_label_declared true
h2_declared true              all_pass true
status: GO_FORMAL_TRAINING    accepted_candidate: V7_candidate_009
config_sha256: 07ab27f7...    contract_violations: []
```

The six files were generated into a staging directory
(`reports/v2_cy_jn_2025/formal_training_v7_c009/`, since removed), each
verified byte-identical to the live one after installation.
`training_readiness_status` was written there by `--finalize` from a
`pretraining_validation_results.json` produced on these sources by
`tools/make_pretraining_validation_v7.py` (`--manifests <staging> --audit
reports/local_da_v7_2026-11-25/audit/summary.json --tests-passed`); the tool
gained the two directory arguments so the live set was never generated in
place and silently accepted.

## Not in this re-freeze

- **Any formal run.** The evidence that the anchored protocol learns is still
  one seed at 4.4% of the per-seed episode floor, and it now says the best it
  reaches is the zero ceiling.
- **The zero ceiling itself.** That the market pays the LMP on both legs and
  therefore caps participant gain at the truthful declaration is a
  market-design property, not a trainer defect. It belongs to the M1 decisions
  (`Q-D1` to `Q-D8`, `Q-E1`) and is not changed here.
- **The aborted validation day.** `2021-11-12` aborts with
  `PRICE_SOLVE_FAILED`; the block score charges for it rather than fixing it.
- **ESS17's residual loss**, measured at `-46.3` CNY/day at round 3 of the
  candidate-007 minimal run. Inferred as market coupling with the other units'
  quotes; not measured.
- **The frozen-file guard.** `.claude/hooks/protect_frozen.py` denies a write
  when invoked directly, but an Edit of `src/rl_da_gate_v7.py` in this session
  was not blocked. The hook registration, not the hook logic, is the suspect;
  it was not investigated and this re-freeze does not depend on it.
