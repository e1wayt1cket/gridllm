# M5-C3 Fold B: holding out 2021-12-04

Date: 2026-11-29. Scope: run the M5-C3 one-dimensional optimizer with
2021-12-04 held out, then re-clear the frozen winners and the reference arms
at a proved gap. No joint search, no training launch, no change to the
clearing, settlement, band or any frozen file. Fold A's records are untouched.

## 0. Verdict

| Item | Verdict | Evidence |
| --- | --- | --- |
| Both optimizers improve their training objective | `PASS` | 14.15-14.33 → 23.08-23.62 at the default gap; 19.4-20.1 at the proved gap; `tmp/m5c3/opt1d_foldB/` |
| The training optimum sits at the proved-gap peak of the training day | `PASS` | theta 564-569 vs a proved 10-18 curve peaking at 564 (ESS17) / 569+ (ESS9); §3 |
| The held-out day keeps its payoff | `FAIL` | 2021-12-04 pays 0.00 against 267.85 (484) and 144.89 (truthful); §3 |
| Fold B beats the fixed 400 on the three days | `FAIL` | −74.58 (ESS17) and −77.21 (ESS9) CNY/day; §3 |
| Every window solved to the model's optimum | `PASS` | 42/42 day clears `cleared`, 24/24 windows OPTIMAL each, no failure; §6 |
| A relative-1e-6 proof on all windows | `BLOCKED` | 15 windows per unit stopped on `MIPGapAbs = 0.001`, worst achieved gap 3.3e-4; §6 |
| Training succeeded but the held-out day is not served | `PARTIAL PASS` (B) | both conditions above; this is the phase verdict |

## 1. Design

- Training days: 2021-10-18 and 2021-12-14. Held out: 2021-12-04.
- Family: one unit declares `[0.0, 0.4, theta, 0.4]` unchanged all day, the other
  three truthful, exactly as M5-C3. `theta` is the only free parameter; the
  unit cube maps onto `[0, 1500]`.
- CEM (diagonal Gaussian) and CMA-ES (full covariance), population 16,
  20 generations, seed 0, neutral start (unit mean 0.5, spread 0.3), 4 workers,
  `m5c_objective.day_record` as the objective, `-1e6` for any failed day.
- 2021-12-04 produced no feedback during optimisation: the driver evaluates
  the held-out day once, after the winner is frozen (`m5c3_optimize_1d.run_one`).
- Reference arms were re-cleared in the same proved run but never entered the
  search.

Configuration: `--stage pilot`, i.e. population 16 x 20 generations, 320
evaluations per run, 320 clears. Wall clock 58-78 min per run.

Data: the three days are `validation`-block members of the v3 library, with
price dates 2025-10-11, 2025-12-02 and 2025-12-08. `load_pair` re-checks
`bus_active_load_mw.npz` and `bus_reactive_load_mvar.npz` against the library
manifest on every load.

| Artifact | sha256 (first 16) |
| --- | --- |
| `bus_active_load_mw.npz` | `f5a6fddf538928db` |
| `bus_reactive_load_mvar.npz` | `8ff8bd5ed8687aa0` |
| `split.json` | `582a4a22380073f4` |
| `price_curves.npz` | `316595de0e5e4a01` |
| `m5c3_optimize_1d.py` | `0f502e510b883476` |
| `m5c_objective.py` | `3936df387a7e17c1` |
| `m5c_optimizers.py` | `0fd30fdc977ea6d0` |
| `measure_m5a.py` | `b14eea20912d9a1e` |
| `m5c3_proven_gap.py` | `68e65e3af2eb926a` |
| `m2_window_replica.py` | `cf49f2c357c2f27d` |
| `local_da_settlement_v8.py` | `37389199d17bbc5d` |
| `local_da_clearing.py` | `e2d85c2b95dfb4b7` |

## 2. The optimizers

| Unit | Optimizer | theta | default-gap training | proved 10-18 | proved training | held-out 12-04 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ESS17 | CEM | 563.99 | 23.08 | 38.86 | 19.43 | 0.00 |
| ESS17 | CMA-ES | 567.17 | 23.49 | 37.49 | 18.75 | 0.00 |
| ESS9 | CEM | 569.23 | 23.62 | 40.20 | 20.10 | 0.00 |
| ESS9 | CMA-ES | 568.95 | 23.59 | 40.20 | 20.10 | 0.00 |

Frozen quotes are `[0.0, 0.4, theta, 0.4]` in all four runs. "Proved training"
is the mean of 10-18 and 12-14 at the proved gap; 12-14 is zero for every arm,
so it is half the 10-18 value.

Convergence (best training value per generation, 20 generations):

| Unit | Optimizer | gen 0 | gen 10 | gen 19 | last improvement |
| --- | --- | ---: | ---: | ---: | ---: |
| ESS17 | CEM | 14.33 | 21.68 | 23.08 | 16 |
| ESS17 | CMA-ES | 14.33 | 21.16 | 23.49 | 17 |
| ESS9 | CEM | 14.15 | 23.22 | 23.62 | 19 |
| ESS9 | CMA-ES | 14.15 | 23.08 | 23.59 | 15 |

Both optimizers climb and stall in the high 500s; the CEM and CMA-ES winners
differ by 0.3-3.2 in `theta`, so the training surface near its optimum is flat
enough that the exact value is not identified at this budget.

## 3. Proved-gap re-clear

All arms on all three days, `tmp/m5c3/proven_gap_foldB.json`. CNY per day.

| Unit | Arm | 10-18 | 12-04 (held out) | 12-14 | 3-day mean |
| --- | --- | ---: | ---: | ---: | ---: |
| ESS17 | truthful | −52.09 | 144.89 | −112.53 | −6.57 |
| ESS17 | 400 | 7.30 | 255.29 | 0.00 | 87.53 |
| ESS17 | 484 | 24.18 | 267.85 | 0.00 | 97.34 |
| ESS17 | 493 | 26.28 | 203.18 | 0.00 | 76.49 |
| ESS17 | **Fold B, CEM 564** | **38.86** | **0.00** | 0.00 | 12.95 |
| ESS17 | Fold B, CMA-ES 567 | 37.49 | 0.00 | 0.00 | 12.50 |
| ESS17 | Fold B, 569 | 36.87 | 0.00 | 0.00 | 12.29 |
| ESS9 | truthful | −45.04 | 128.20 | −152.94 | −23.26 |
| ESS9 | 400 | 7.26 | 264.56 | 0.00 | 90.61 |
| ESS9 | 484 | 24.01 | 271.05 | 0.00 | 98.35 |
| ESS9 | 493 | 26.10 | 271.73 | 0.00 | 99.27 |
| ESS9 | **Fold B, CEM 569** | **40.20** | **0.00** | 0.00 | 13.40 |
| ESS9 | Fold B, CMA-ES 569 | 40.20 | 0.00 | 0.00 | 13.40 |
| ESS9 | Fold B, 564 | 39.13 | 0.00 | 0.00 | 13.04 |

Deltas, three-day mean:

| Unit | Arm | vs truthful | vs 400 | vs 484 |
| --- | --- | ---: | ---: | ---: |
| ESS17 | Fold B CEM | +19.52 | −74.58 | −84.39 |
| ESS17 | Fold B CMA-ES | +19.07 | −75.03 | −84.84 |
| ESS9 | Fold B CEM | +36.66 | −77.21 | −84.95 |
| ESS9 | Fold B CMA-ES | +36.52 | −77.35 | −85.09 |

Held-out day alone: −144.89 (ESS17) and −128.20 (ESS9) against truthful,
−255.29 and −264.56 against 400, −267.85 and −271.05 against 484.

The training day moves the other way: Fold B earns 38.86-40.20 on 10-18 against
24.0-26.3 for 484/493 and 7.3 for the 400 control, so the optimizer is not
failing — it is optimising the objective it was given, and that objective
contains no day on which the ask has to stay under a cliff.

## 4. The gap drift is ask-dependent

The optimizer trained at the protocol's 1% gap. Re-clearing the ESS17 CEM
winner shows the default-gap value is 46.17 on 10-18 against 38.86 proved — a
drift of 7.3 CNY/day at `theta` = 564, while at 484 the same comparison moves
by 0.3 (23.9 → 24.18 in the M5-C2 scan). The drift does not move the argmax:
the proved 10-18 curve falls from 564 to 569 (38.86 → 37.49 → 36.87 for ESS17)
in the same direction the default-gap search moved, and ESS9 rises to 569 in
both. But it does mean a cross-arm comparison must use proved values, and it
bounds nothing at the default gap.

## 5. What this does and does not say

- The held-out day is a **known day**: this is a leave-one-day-out diagnostic
  on data already used by M5-C2 and M5-C3, not a blind test and not a
  cross-season claim. The other two days are in the same 2021 Q4 window.
- The result is stable, not noisy: the ask is above 12-04's clearing price, so
  the unit is not dispatched at all, in every window. There is no
  "sometimes it works" reading to report.
- The value of one day's information is measured: 267.85-271.05 CNY on 12-04
  for the 484 level. That is what Fold B's design removes.
- The fixed level is therefore day-dependent, and a single declaration is a
  bet on the price shape of the days it will be used on. This is the same
  caveat M5-C3 raised for portability, now with the failure case constructed.
- It does not say the optimizer is weak, nor that 484/493 generalise. Fold A's
  held-out day could not discriminate; Fold B's could, and the answer is that
  the level does not transfer when the day is absent from training.

## 6. Solver status and proof record

- 42 day clears: 7 arms x 2 units x 3 days, all `cleared`, zero failures.
- 24/24 windows OPTIMAL in every record; no 300 s timeout.
- 15 windows per unit certified through the pinned `MIPGapAbs = 0.001`:
  every arm's two 12-14 windows (the near-zero-objective day) plus one
  truthful 12-04 window. Worst achieved relative gap 3.3e-4; the absolute
  certificate bounds each such window's payoff error at 0.001 CNY.
- `MIPGapAbs` was not modified; `gap_tolerance = 0.0` only sets `MIPGap = 1e-6`.

## 7. Verdict

**B — PARTIAL PASS.** Both optimizers improve their training objective and stop
at the training day's proved peak, so the training half works. On the held-out
day the frozen quote earns zero: −267.85 and −271.05 against the 484 level,
−144.89 and −128.20 against truthful. The one-dimensional level is
day-dependent and does not transfer across the days measured.

## 8. Untested

- `NOT_TESTED` — any day outside 2021 Q4; the library has no other real price
  days, so no cross-season claim is possible.
- `NOT_TESTED` — folds that train on the cliff day and hold out a rising day;
  fold C would hold out 10-18 and is not run.
- `NOT_TESTED` — the joint four-coordinate search and per-unit declaration;
  the family fixes three coordinates.
- `NOT_TESTED` — the default-gap training objective's effect on other arms;
  only the ESS17 CEM winner was re-checked at both gaps.
- `BLOCKED` — a relative-1e-6 proof on the 15 absolute-gap windows, by the
  pinned `MIPGapAbs`; the economic tolerance is stated instead.

## 9. Artifacts

- `tmp/m5c3/opt1d_foldB/*.json` — four slots with per-generation history and
  frozen quotes.
- `tmp/m5c3/proven_gap_foldB.json` — 42 proved day clears with per-record
  optimal and absolute-gap counts.
