# Minimal anchored run on candidate 007: three rounds, and what the corner is

`runs/MIN_local_da_v7_c007_seed71`, seed 71, 20 training days, 8 validation
days, 3 exposures, `--max-episodes 60`, `--early-stop-patience 1`. It is not a
formal launch (`formal_launch: false`); it exists to test the re-frozen
`anchor_weight = 0.01` on the launcher's own path, which the 40-episode arms
never did.

```
PYTHONPATH=src python src/train_local_da_v7.py --seed 71 --exposures 3 \
  --min-rounds 3 --max-rounds 3 --early-stop-patience 1 --max-episodes 60 \
  --run-id MIN_local_da_v7_c007_seed71 --train-days 20 --validation-days 8
```

Recorded: `anchor_weight 0.01`, `advantage_hinge_delta 0.1`,
`hinge_twin_gap_weight 1.0`, code revision `287b25e`, 2026-11-24 13:16 to
14:27, `stop_reason: early_stop`, 60 episodes, 1440 critic updates (6.8% of the
frozen per-seed floor of 21,120).

## Validation

| round | episode | cleared | mean fleet delta | median | days > 0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 20 | 7/8 | -57.45 | -31.40 | 2/7 |
| 2 | 40 | 8/8 | -417.41 | -480.99 | 0/8 |
| 3 | 60 | 7/8 | **+59.38** | +41.31 | 6/7 |

Per-unit mean delta, CNY/day:

| round | ESS9 | ESS14 | ESS17 | ESS27 |
| --- | --- | --- | --- | --- |
| 1 | +37.4 | -84.6 | -62.1 | +51.8 |
| 2 | +54.6 | +40.7 | -533.9 | +21.2 |
| 3 | +60.6 | +17.0 | -46.3 | +28.1 |

Three units are positive at round 3 and the fleet is net positive. ESS17 is the
only negative unit, and its loss falls from -533.9 at round 2 to -46.3.

Aborted days: round 1 `2021-11-12 block 18 PRICE_SOLVE_FAILED`, round 3
`2021-12-08 block 4 BASELINE_INFEASIBLE`. Both are the pricing-certificate
failure mode recorded in `REFREEZE_V7_006.md`, not a policy outcome, and they
are different days, so the three rounds are not scored on the same day set.

## The corner is a training product, not an initial state

Measured on an untrained policy with the same seed and construction
(`tmp/diag_corner_unit.py --seed 71`): every quote logit is within ±0.15, and
ESS17 opens at `[77.3, 0.19, 0.0, 0.4]` — mid-box. This agrees with
`MIN_training_report.md`'s round-1 quotes of 71-77 and 49-154 and contradicts
the parenthetical in `EXPERIMENTS_knobs.md` §6 ("including the untrained round
1"). The corner appears only after updates run.

## ESS17 escapes by closing its gate, not by moving its prices

Per-unit quote state at the run's checkpoints, first validation block:

| checkpoint | unit | gate probs | quote logits | evaluated quote |
| --- | --- | --- | --- | --- |
| step 936 (r2) | ESS17 | 0.833 / 0.786 | +4.41, +3.52, +3.95, +3.09 | 150.0 / 0.400 / 300.0 / 0.400 |
| step 1416 (r3) | ESS17 | **0.037 / 0.106** | +4.69, +3.97, +2.21, +4.03 | **0 / 0.400 / 0 / 0.400** (truthful) |

The round-3 policy did not walk ESS17's prices back from the corner; its quote
logits are still saturated. It closed both gates instead, and a closed gate
means the unit bids truthfully. That is why the unit's loss falls by an order
of magnitude while its quote logits are unchanged.

The gate is the only handle that can do this: gate logits pass through
`GATE_LOGIT_BOUND * tanh(raw / 4)`, so their derivative never vanishes, while
the quote fraction map `map_fraction` has a quadratic tail whose derivative
decays like `z^-3` beyond `|z| = 2.5`:

| quote logit | `d(anchor price leg)/dz` |
| --- | --- |
| 0.50 | 2.34e-1 |
| 2.50 | 3.88e-1 |
| 4.60 | 3.90e-5 |
| 6.57 (the 006 checkpoint's corner) | 5.76e-6 |

The anchor's pull on ESS17's price legs is about 4.1e4 times weaker at the
corner than mid-box, and the economic term is about zero there because a quote
of 150 / 300 does not clear. Neither term can walk a unit back out; only the
gate can, and it did.

## Selection

`best` is round 2 (`-417.41`, 0 aborted days) although round 3 scores `+59.38`
with 7 cleared days. `train_local_da_v7.selection_key` ranks aborted days before
the mean, which is the approved precedence; at this scale it selects the worse
policy. Nothing here changes that rule — it is recorded because a formal run at
this calibration would deploy round 2.

## Verdict

`PASS` — with `anchor_weight = 0.01`, the quantity collapse does not appear on
the launcher's path, and the fleet delta at round 3 is positive
(`eval_history.json`, 6 of 7 scored days > 0).

`PASS` — ESS17's corner is a training product (untrained quotes mid-box) and is
neutralized at round 3 by gate closure (gate probabilities 0.037 / 0.106 with
saturated quote logits).

`NOT_TESTED` — the Test and holiday blocks: this run scores validation only.
`NOT_TESTED` — any second seed or any run at the frozen budget; one run, 6.8% of
the per-seed update floor, no repeated arm.

`INFERRED` — the -46.3 residual on ESS17 is market coupling with the other
units' quotes rather than a remaining quote defect, because the unit bids
truthfully in evaluation; this is not measured separately.
