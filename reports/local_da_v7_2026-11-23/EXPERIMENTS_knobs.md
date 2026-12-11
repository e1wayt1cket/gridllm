# Knob experiments on the minimal run

Four arms replay the minimal run's frozen schedule (`seed 71`, 20 training days
in order, 8 validation days, 40 episodes = 2 rounds) with exactly one knob
changed. The driver reproduces the launcher's episode order and round
boundaries; it writes no run directory and no checkpoint.

```
PYTHONPATH=src python tmp/exp_arms.py --tag A_base     --episodes 40 --hinge-delta 0.10 --anchor-weight 0.0
PYTHONPATH=src python tmp/exp_arms.py --tag B_hinge002 --episodes 40 --hinge-delta 0.02 --anchor-weight 0.0
PYTHONPATH=src python tmp/exp_arms.py --tag C_anchor001 --episodes 40 --hinge-delta 0.10 --anchor-weight 0.01
PYTHONPATH=src python tmp/exp_arms.py --tag D_budget60  --episodes 60 --hinge-delta 0.10 --anchor-weight 0.0
python tmp/exp_report.py
```

Outputs: `experiments/<tag>.json` and `experiments/arm_summary.json`.

## Result

| Arm | Knob | Updates | Val r1 | Val r2 | Val r3 | Final charge/discharge quantity |
| --- | --- | --- | --- | --- | --- | --- |
| A | none (δ=0.10, anchor=0) | 240 | -57.4 | -2415.0 | — | 0, 0, 0.40, 0 |
| B | δ 0.10 → 0.02 | 240 | -57.4 | -2419.8 | — | 0, 0, 0.40, 0 |
| C | anchor 0 → 0.01 | 228 | -57.4 | -417.4 | — | 0.40, 0.40, 0.40, 0.40 |
| D | 60 episodes | 480 | -57.4 | -2415.0 | -2422.4 | 0, 0, 0.40, 0 |

Fleet delta in CNY per day, deterministic policy on the 8 validation days.
Quantities are the mean over the 24 blocks of the first validation day, in MW.

Per-unit validation mean at round 2:

| Arm | ESS9 | ESS14 | ESS17 | ESS27 |
| --- | --- | --- | --- | --- |
| A | -638 | -639 | -466 | -672 |
| B | -646 | -644 | -463 | -668 |
| C | +55 | +41 | -534 | +21 |
| D (r3) | -648 | -645 | -460 | -669 |

## 1. The driver reproduces the recorded run

`PASS`. Arm A's 40 episodes match `runs/MIN_local_da_v7_c006_seed71b/episodes.csv`
episode by episode (the 38 episodes captured before the first attempt was
stopped agreed to 0.005 reward units, the log's print precision), and its round
2 validation is -2415.0 against the recorded -2415.05, with the same per-unit
breakdown. Round 1 is -57.4 in every arm, as it must be: no updates have run.

## 2. The anchor, not the hinge floor, holds the quantity leg

`PASS` (arm C), `FAIL` (the hinge-floor hypothesis, as tested).

Arm C is the only arm in which any unit keeps a non-zero quantity. All four
declared 0.40 MW on both legs in every one of the 24 blocks (minimum 0.38 on
ESS27, 0.40 elsewhere), and the round-2 fleet delta improves by a factor of 5.8,
from -2415.0 to -417.4. Three of the four units are positive against the
truthful counterfactual (+55, +41, +21); the whole remaining loss is ESS17.

The anchor used is the smallest positive value on the frozen calibration grid.
`anchor_weight = 0` exists because every grid value failed the calibration's
probe rule; that rule probes a frozen critic for 200 steps and rejects a weight
that parks the policy within 2% of the box width from truthful. Arm C shows the
value it rejected is the one that keeps the quantity leg alive over 40 training
episodes. The rule measured a static critic; the failure it was meant to prevent
does not occur under a trained one.

## 3. Lowering `advantage_hinge_delta` was not a test of the hinge

`FAIL` for the hypothesis "the floor `advantage_hinge_delta = 0.10` stops the
learning", `NOT_TESTED` for the hinge as a whole.

Arm B changes the round-2 fleet delta from -2415.0 to -2419.8 and the quote
table not at all. The reason is structural: the effective floor is
`delta_eff = max(hinge_twin_gap_weight * |Q1 - Q2|, advantage_hinge_delta)` with
`hinge_twin_gap_weight = 1.0`, and the mean twin gap at these updates is
0.106–0.163, already above 0.10. Lowering the constant from 0.10 to 0.02 leaves
the binding term where it was. The experiment says the constant is not the
binding floor; it does not say the twin-gap floor is harmless. A test of the
hinge needs `hinge_twin_gap_weight` reduced as well.

## 4. The hinge is not silent during training

`FAIL` for the static reading in `DIAGNOSIS_min_run.md` §5 as a description of
training. Measured inside the arms, from the stats `update()` already returns
but the launcher discards:

| Arm | ESS9 | ESS14 | ESS17 | ESS27 | Mean actor loss | Zero-loss fraction |
| --- | --- | --- | --- | --- | --- | --- |
| A | .19→.25 | .20→.26 | .31→.31 | .30→.42 | -0.058 | 0 |
| B | .24→.30 | .22→.34 | .36→.38 | .32→.43 | -0.066 | 0 |
| C | .20→.21 | .18→.26 | .24→.27 | .29→.36 | -0.039 | 0 |
| D | .22→.29 | .23→.27 | .31→.30 | .36→.38 | -0.063 | 0 |

(First half → second half of the update stream, fraction of the batch in which
`advantage > delta_eff`.)

The hinge fires on 19–43% of every batch and the actor loss is non-zero in every
update. The 96–100% silence measured earlier is a property of the states the
*collapsed* policy visits, where every quote is roughly as bad as truthful:
a consequence of the collapse, not its cause. Arm B confirms that firing more
often does not by itself restore the quantity.

## 5. More budget does not recover the collapse

`FAIL` for "the budget is what stops recovery", within the range tested. Arm D
runs the arm A schedule to 60 episodes, i.e. the round 3 the recorded run never
validated. Round 3 is -2422.4 against round 2's -2415.0: flat, not recovering,
and no unit leaves the quantity-zero corner. The frozen formal budget is
900–1350 episodes, so this does not reach the formal scale; it does establish
that the collapsed point is not a round-2 transient.

## 6. ESS17 goes to the price corner

`PASS` (measured). In all four arms ESS17 quotes both prices and both
quantities at their upper bounds — charge 150 and 0.40, discharge 300 and 0.40
— in every block, in every arm, including the untrained round 1. Its round-2
delta is -466 in arms A/B/D and -534 in arm C. The isolation measurement on
2021-10-18 put the same quote at -280.4 with full quantity while the other
three units stood aside.

This is a second failure mode, independent of the quantity collapse and not
addressed by the anchor: a corner-saturated actor whose quote is worse than
truthful on every arm.

## What this changes

- The quantity collapse is an anchor problem (`anchor_weight = 0`), not a
  hinge-floor problem.
- The calibration rule that selected `anchor_weight = 0` is the object to
  revisit; its probe measured a frozen critic.
- The hinge's silence at the deployed states is a symptom; during training it
  is active.
- A corner-saturated unit can survive every arm and must be handled separately.
- The budget conclusion is limited to 60 episodes.

## Next, in priority order

1. **Re-calibrate the anchor on a trained critic.** `anchor_weight` is a frozen
   interface, so the outcome is a new candidate and a re-freeze, not an in-place
   edit. The rule to revisit is the 200-step probe against a frozen critic; arm
   C shows it rejects the value that works.
2. **Locate ESS17's corner.** It saturates in every arm including the untrained
   round 1, so it is not a learning product. Isolate whether its cause is the
   actor's tanh saturation, the reward scale at its bus, or its price
   environment.
3. **Test the hinge on its binding term**, only after 1 and 2:

   ```
   PYTHONPATH=src python tmp/exp_arms.py --tag E_twin0 --episodes 40 \
     --hinge-delta 0.02 --twin-gap-weight 0.0
   ```

## Not tested

- One seed, two rounds, four arms. No arm was repeated.
- `hinge_twin_gap_weight` was not varied; the hinge's own floor is untested.
- No arm re-calibrated the anchor by the frozen rule; 0.01 was taken as the
  smallest grid value. The rule's own verdict on a trained regime is open.
- Nothing here says what the formal 90-day run would do: the collapse is
  measured at 1.1% of the frozen update budget (240–480 against 21,120).
- ESS17's corner was observed, not explained; no arm isolates its cause.
- Arm C aborted one training episode (2021-07-21 block 5, `CLEAR_UNPROVEN`),
  so it trained on 39, not 40, episodes.
