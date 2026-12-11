# M5-C3: the 475 peak under a proved re-clear

Date: 2026-11-27. Scope: re-clear the truthful, 400 and 475 arms on the M5-C2
scan's three days with the exact dispatch solved to the model's optimum, and
record what the pinned clearing can and cannot prove. No frozen file, quote
map, settlement formula or band was touched. No training was launched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Verdict

| Item | Verdict | Evidence |
| --- | --- | --- |
| 475 beats 400 after the re-clear | `PASS` | +8.67 (ESS17) and +6.82 (ESS9) CNY/day on the three-day mean; `tmp/m5c3/proven_gap.json` |
| The 400 control reproduces M5-C to the digit | `PASS` | ESS17 7.3045 / 255.287 / 0.0 and ESS9 7.26 / 264.56 / 0.0, identical to the default-gap scan |
| Every window proved at a relative gap of 1e-6 | `BLOCKED` | 7 windows per unit stopped on the pinned model's `MIPGapAbs = 0.001`, worst achieved relative gap 3.3e-4 |
| The payoff margin is above the proof tolerance | `PASS` | the margin is 8.67 CNY/day; an absolute-gap window is uncertain by at most 0.001 CNY |
| 475 is the argmax of the one-dimensional family | `FAIL` | 484 beats it by +1.14 (ESS17) and 493 by +1.84 (ESS9) at the proved re-clear; §2b |
| CEM / CMA-ES locate the peak | `PASS` | both optimizers settle at 481.4-493.6, within 1 CNY of the re-cleared argmax; `tmp/m5c3/opt1d/`, `tmp/m5c3/proven_gap_opt.json` |
| Three-fold holdout | `NOT_TESTED` | only fold A ran; its held-out day 12-14 has no discrimination above ~325 |

## 1. Method

`reports/v8/prototype/m5c3_proven_gap.py` wraps
`m2_window_replica.clear_window` with `gap_tolerance=0.0`, which passes
Gurobi `MIPGap = 1e-6` (`ClearingModel(mip_gap=...)`; the pinned model also
sets `MIPGapAbs = 0.001`). Each cleared record counts its 24 windows that the
exact solve returned `OPTIMAL` and, among them, those that stopped on the
absolute tolerance; the achieved relative gap is kept alongside. Arms are the
truthful vector, the 400 control and the 475 peak in the M5-C2 family
`[0.0, 0.4, theta, 0.4]`, other units truthful, on 2021-10-18 / 12-04 / 12-14.

## 2. The result

CNY per day per unit, proved re-clear. `abs` is the number of the day's windows
certified through the absolute tolerance.

| Unit | Arm | 10-18 | 12-04 | 12-14 | Mean | abs windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ESS17 | truthful | −52.09 | 144.89 | −112.53 | −6.57 | 3 |
| ESS17 | 400 | 7.30 | 255.29 | 0.00 | 87.53 | 2 |
| ESS17 | **475** | **22.08** | **266.53** | **0.00** | **96.20** | 2 |
| ESS9 | truthful | −45.04 | 128.20 | −152.94 | −23.26 | 3 |
| ESS9 | 400 | 7.26 | 264.56 | 0.00 | 90.61 | 2 |
| ESS9 | **475** | **21.92** | **270.36** | **0.00** | **97.43** | 2 |

Deltas: 475 minus 400 is **+8.67** (ESS17) and **+6.82** (ESS9) CNY/day; 475
minus truthful is **+102.77** and **+120.69**. The default-gap scan's margins
were +9.3 and +7.4, so the re-clear costs the peak 0.6-0.7 CNY/day and does not
move the ordering. The truthful arm is the one that moves: ESS17 10-18
−43.4 → −52.09 (M5-C already recorded the proved −52.1) and ESS9 12-14
−157.7 → −152.94.

## 2b. The optimizer pilot and the re-cleared argmax

CEM (diagonal) and CMA-ES (full covariance) ran fold A — training 10-18 and
12-04, held out 12-14 — from a neutral distribution over the whole band (unit
mean 0.5, spread 0.3; `theta` = 750 at the mean), population 16, 20
generations, both units, seed 0. All four runs completed with no failed day;
each made 320 clears and took 34-65 min.

| Unit | Optimizer | theta | fold-A mean | held-out 12-14 |
| --- | --- | ---: | ---: | ---: |
| ESS17 | CEM | 481.4 | 148.23 | 0.00 |
| ESS17 | CMA-ES | 484.2 | 148.85 | 0.00 |
| ESS9 | CEM | 493.6 | 152.03 | 0.00 |
| ESS9 | CMA-ES | 492.2 | 151.80 | 1.1e-8 |

The winners were re-cleared with the proof of §1 (`tmp/m5c3/proven_gap_opt.json`):

| theta | ESS17 | ESS9 | fleet total |
| ---: | ---: | ---: | ---: |
| 475 | 96.20 | 97.43 | 193.63 |
| **484** | **97.34** | 98.35 | **195.69** |
| 493 | 76.49 | **99.27** | 175.76 |
| 500 | 44.61 | 51.79 | 96.40 |

Per day: 10-18 rises monotonically with `theta` (27.07 / 27.22 at 500), 12-14
is zero above ~325, so the three-day mean is decided by 12-04's cliff — ESS17
drops after 484 (267.9 → 203.2 → 106.8) and ESS9 after 493 (271.7 → 128.2).
Both optimizers therefore landed within 1 CNY of the measured per-unit argmax
(484 and 493), and 475 is a 25-CNY grid artefact, though only 1.1-1.8 CNY/day
low. Both deltas over 475 exceed the absolute certificate (13 windows x 0.001
CNY per unit) by more than two orders of magnitude.

The peak is unit-specific: a single fleet-wide level is a compromise, and 484
is the best measured one (195.69 against 175.76 at 493). The pilots' held-out
day carries no information above ~325, so fold A alone cannot distinguish
generalisation from fit.

## 3. What the proof does and does not cover

All 18 day records returned 24/24 windows `OPTIMAL`; no window hit the 300 s
limit. The seven windows per unit that stopped on `MIPGapAbs` are on the
12-14 day and the 12-04 truthful day, where the window objective is small, so
the relative gap exceeds the replica's `CERTIFIED_GAP = 1e-4` while the
absolute certificate is 0.001 CNY. The pinned clearing sets `MIPGapAbs`
unconditionally; changing it is a frozen-file edit and was not done. Because
the absolute certificate bounds a window's payoff error at 0.001 CNY and the
smallest reported margin is 6.82 CNY/day across 24 windows, the ordering in §2
is not an artifact of that tolerance.

## 4. Status against M5-C2

- The M5-C2 §2.4 caveat — "the 475 peak must be re-cleared at a proven gap
  before it is called an improvement over 400" — is answered: the peak stands.
- The M5-C2 recommendation to use 475 rather than 400 as M7 D4's reference
  fixed level is supported but understates the peak on these three days: the
  measured reference there is 484 for a fleet-wide level, or 484 / 493 per
  unit. Those three days are validation-block days, and the train block's
  optimum is lower (M5-C4).
- The 25-CNY scan's per-day peaks (575 / 475 / ~325) are unchanged; only the
  three-day mean was re-cleared.
- Fold B (train 10-18 + 12-14, hold out 12-04) is recorded separately in
  `reports/v8/M5C3_fold_b.md`: the optimizers reach 564-569, the held-out day
  pays zero, and the level does not transfer when the cliff day is absent.
- The level was then fitted on the train block, recorded in
  `reports/v8/M5C4_train_fitted_level.md`: over 60 measured train days 375
  earns 14.4 / 14.1 CNY/day more than 484 / 493, so 484/493 is a
  validation-fitted level, not a portable reference.

## 5. Handover

The one-dimensional optimizer driver is
`reports/v8/prototype/m5c3_optimize_1d.py`. It maps the unit cube onto
`[0, 1500]`, calls `m5c_objective.day_record` for each training day, scores a
failed day `-1e6`, and checkpoints every generation under the output directory;
an incomplete slot is refused rather than overwritten. The pilot is population
16, 20 generations, fold A, both units, both optimizers, 4 workers:

```
PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype" \
  output/runtime/load_market_20261113/Scripts/python.exe \
  reports/v8/prototype/m5c3_optimize_1d.py --stage pilot --workers 4
```

Measured cost: the M5-C calibration is 12.1 s per training-day clear, and the
smoke's 2 candidates x 1 generation over two days settled in 34 s including
worker startup. The pilot is therefore roughly 2 h (640 clears per run at 4
workers, four runs). The optimizers start from a neutral distribution over the
declared band (unit mean 0.5, spread 0.3) rather than from the 400 control.

Slots are reusable only at the budget they were run under, so a pilot slot
cannot stand in for a formal one; slots written before the budget was recorded
derive `generations` from `evaluations / population`. A formal run must use its
own `--out`; it is not recommended, because the one-dimensional family is
bracketed to within 2 CNY by the grid and this re-clear.

The optimizer's winner is re-cleared with the same proof as the scan peak:

```
... m5c3_proven_gap.py --thetas <theta> --out tmp/m5c3/proven_gap_opt.json
```

`--thetas` accepts a comma list and `--units` defaults to both units. Each
candidate adds 6 day clears; the four-candidate run above took 12 min at 4
workers.

## 6. Untested

- `NOT_TESTED` — folds B and C, whose held-out days (12-04 and 10-18) would
  discriminate where 12-14 does not; about 6 h at the pilot budget.
- `NOT_TESTED` — the formal population-32, generation-50 budget; not run, see §5.
- `NOT_TESTED` — the joint search over the four quote coordinates (charge ask,
  quantities) and per-unit declaration; the one-dimensional family fixes three.
- `NOT_TESTED` — seasons other than 2021 Q4; days other than the scan's three.
- `NOT_TESTED` — consumer and generator incidence; the arm-level ledgers were
  not stored, unchanged from M5-C.
- `BLOCKED` — a relative-1e-6 proof on the seven absolute-gap windows, by the
  pinned `MIPGapAbs`; the economic tolerance is stated instead.

## 7. Artifacts

- `tmp/m5c3/proven_gap.json` — 18 records with per-record optimal/absolute-gap
  counts and the full ledgers.
- `tmp/m5c3/proven_gap_opt.json` — 30 day clears over 475 / 484 / 493 / 500,
  both units, three days; all days cleared, 13 absolute-gap windows per unit.
- `tmp/m5c3/opt1d/*.json` — the four pilot slots, with per-generation
  best-value history.
- `tests/test_m5c3.py` — 5 fast tests: family mapping, candidate naming, summary
  deltas, a failed day denying the comparison, an absolute-gap window still
  proven. `python -m pytest tests/test_m5c3.py -q` → 5 passed.
