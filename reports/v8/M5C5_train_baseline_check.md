# M5-C5: the 375 baseline under a proved gap and on the full 90-day train block

Date: 2026-11-30. Scope: (a) re-clear asks 325 / 375 / 484 on four
representative train days at the proved MIP gap, and (b) complete the third
30-day chunk of the train-block scan, so the 375-versus-484 claim rests on
90 measured days instead of 60. No training, no joint search, no frozen file,
settlement formula, quote map or clearing band was touched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Verdict

| Item | Verdict | Evidence |
| --- | --- | --- |
| 375 beats 484 on the 4-day proved re-clear | `PASS` | +12.00 (ESS17) / +13.08 (ESS9) CNY/day; `tmp/m5c3/proven_gap_train4.json`; §2 |
| 375 beats 484 on the full 90-day train block | `PASS` | +9.30 / +8.64 CNY/day; `tmp/m5c3/scan_train90.json`; §3 |
| The 4-day mean orders 375 > 325 > 484 | `PASS` | both units; §2 |
| 375 is identified above 325 | `FAIL` | 90-day margin is +0.61 / +1.88, inside the 325-400 plateau width; §3.2 |
| A single fixed level has no seasonal drift | `FAIL` | per-month optimum runs 325-493; §3.3 |
| Every scan day cleared | `PASS` | 720/720 records cleared, zero failures; §3.1 |
| The proved gap covers the 90-day mean | `NOT_TESTED` | only four days were re-cleared at 1e-6; §5 |
| The 30-day completion matches M5-C4's stratified bound | `FAIL` | measured 375-484 shift -5.07 / -5.47 against the -0.65 / -0.47 bound for 375-475; §4 |

## 1. Method

**Phase 1 — proved re-clear.** `m5c3_proven_gap.py` gained `--dates` (it already
had `--units`); the date set now threads through `run`, `summarize` and the
`proven` flag, with the M5-C three days as the default. Arms are the truthful
vector, the 400 control and the candidate asks 325 / 375 / 484 in the
one-dimensional family `[0.0, 0.4, theta, 0.4]`, other units truthful.
`gap_tolerance=0.0` sets Gurobi `MIPGap = 1e-6`; the pinned model's
`MIPGapAbs = 0.001` is not modified.

The four days were chosen from the 60-day scan to cover four regimes, not to
favour an arm:

| Day | 60-day 375-484 (ESS17 / ESS9) | Why chosen |
| --- | ---: | --- |
| 2022-06-18 | +93.68 / +97.49 | 375 wins large |
| 2021-11-29 | -44.87 / -38.66 | 484 wins; the ordering flips |
| 2021-12-02 | 0 / 0 | all levels zero; is zero a no-trade or a numerical artefact? |
| 2022-06-12 | ~0 / +0.05 | high-price flat day, the largest absolute 1% drift |

**Phase 2 — the remaining 30 train days.** `m5c2_scan.py` on
`tmp/m5c3/train90_3.txt` (2022-09-02 to 2022-12-27) at levels
325 / 375 / 484 / 493, 6 workers, the protocol's default MIP gap. Merged with
the existing `scan_train90_c1.json` and `_c2.json` by `m5c3_merge_scan.py`.

## 2. The proved re-clear

CNY per day per unit; proved gap. Every record is 24/24 windows `OPTIMAL`.

| Day | Unit | truthful | 400 | 325 | 375 | 484 | 375-484 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022-06-18 | ESS17 | 24.56 | 103.25 | 87.28 | 97.92 | 4.25 | +93.67 |
| 2021-11-29 | ESS17 | -37.18 | 56.75 | 42.59 | 51.79 | 97.47 | -45.68 |
| 2021-12-02 | ESS17 | -54.14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2022-06-12 | ESS17 | 595.93 | 732.24 | 732.24 | 732.24 | 732.24 | ~0 |
| **mean** | ESS17 | 132.29 | **223.06** | 215.53 | 220.49 | 208.49 | **+12.00** |
| 2022-06-18 | ESS9 | -1.38 | 105.57 | 90.15 | 100.43 | 2.94 | +97.49 |
| 2021-11-29 | ESS9 | -16.96 | 60.77 | 46.89 | 48.84 | 94.05 | -45.21 |
| 2021-12-02 | ESS9 | -111.67 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2022-06-12 | ESS9 | 637.26 | 780.15 | 780.15 | 780.15 | 780.15 | ~0 |
| **mean** | ESS9 | 126.81 | **236.62** | 229.30 | 232.36 | 219.28 | **+13.08** |

Readings:

* The 4-day mean orders **375 > 325 > 484** for both units, and the 375-over-484
  gap is the same order as the 60-day (+14.4) and 90-day (+9.3) values.
* The per-day ordering is not stable: 484 wins 2021-11-29 and 375 wins
  2022-06-18 by a wide margin. That is the day-dependence Fold B constructed,
  not a defect of the comparison.
* The zero day is a **no-trade** day: SOC stays 0.5 to 0.5, all arms pay 1e-10
  or less, and the 0.00 is the avoidance of the truthful loss, not a profitable
  dispatch.
* The high-price day is flat at every level to 1e-3 CNY, so it cannot carry a
  delta either way; it is included because its objective is the largest and so
  is the 1% gap's absolute error.
* The largest default-to-proved drift is **-6.54 CNY** on 2021-11-29 ESS9's 375
  (default 55.38, proved 48.84). It flips no ordering (484 = 94.05 is still
  first, 325 = 46.89 is still last), but it is the reason cross-arm numbers
  must be proved values.

Certification: 5 absolute-gap windows per unit, all on the near-zero 2021-12-02
day, certified through `MIPGapAbs = 0.001`; each such window's payoff error is
at most 0.001 CNY and the measured values are ~1e-10, so the ordering is not
affected. The model's absolute gap was not modified.

## 3. The full 90-day train block

### 3.1 Coverage and failures

90 days, 4 levels, 2 units = 720 records, all `cleared`, **zero failures**.
The 30 new days are 2022-09-02 to 2022-12-27.

### 3.2 Means

CNY per day per unit, default gap.

| Level | ESS17 | ESS9 |
| ---: | ---: | ---: |
| 325 | 50.02 | 49.74 |
| **375** | **50.63** | **51.62** |
| 484 | 41.33 | 42.97 |
| 493 | 38.89 | 41.63 |

- 375 - 484 = **+9.30 / +8.64**: the advantage survives the full block.
- 375 - 325 = **+0.61 / +1.88**: inside the 325-400 plateau width, so the exact
  point inside the plateau is not identified at this budget. The defensible
  statement remains "the plateau 325-400, sampled best 375", not "375 is the
  optimum".
- 375 - 493 = +11.74 / +9.99.
- Per-day 375 > 484 on 32/90 (ESS17) and 33/90 (ESS9); 484 > 375 on 24 and 23;
  the remaining 34 are ties. The mean advantage is carried by a minority of
  large-gap days.

### 3.3 Per-month optimum

Each cell is the month's mean; the winning level is named.

| Month | n | ESS17 best | ESS17 375-484 | ESS9 best | ESS9 375-484 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021-06 | 7 | 375 | +14.6 | 375 | +13.5 |
| 2021-07 | 8 | 375 | +14.3 | 325 | +16.2 |
| 2021-08 | 7 | 325 | +4.8 | 325 | +3.7 |
| 2021-09 | 1 | 375 | +4.7 | 375 | +4.7 |
| 2021-10 | 10 | 375 | +0.2 | 484 | -0.9 |
| 2021-11 | 7 | 484 | -17.9 | 493 | -16.4 |
| 2021-12 | 6 | 493 | -4.3 | 493 | -4.0 |
| 2022-06 | 7 | 375 | +47.7 | 375 | +45.0 |
| 2022-07 | 7 | 325 | +60.3 | 325 | +60.7 |
| 2022-09 | 8 | 325 | -6.3 | 493 | -5.9 |
| 2022-10 | 9 | 375 | +0.2 | 484 | -3.1 |
| 2022-11 | 7 | 375 | +2.7 | 484 | -0.1 |
| 2022-12 | 6 | 375 | +0.8 | 375 | +1.1 |

The winning level runs from 325 to 493 and the two units disagree in six
months. A single constant is a seasonal compromise by construction; this is
Fold B's conclusion measured on 90 days rather than three.

### 3.4 The two units

They agree on the 90-day ordering (375 best, 484 next) but not on the margin:
375 over 325 is +0.61 for ESS17 against +1.88 for ESS9, and the per-month
winner differs in 2021-07, 2021-10, 2022-09, 2022-10 and 2022-11. The two units
must be reported separately; a fleet-wide level is itself a compromise.

## 4. The 30-day completion against the earlier bound

M5-C4 §4 bounded the effect of the 30 unscanned days at -0.65 (ESS17) and
-0.47 (ESS9) CNY/day for the **375-475** contrast, using a 36-day stratified
sample. The measured 60-day-to-90-day shift of the **375-484** contrast is
**-5.07 / -5.47**. Back-solving the added chunk from the two block means:

| Unit | added-chunk 375 | added-chunk 484 | added-chunk 375-484 |
| --- | ---: | ---: | ---: |
| ESS17 | 19.56 | 20.40 | -0.84 |
| ESS9 | 20.27 | 22.55 | -2.28 |

So the added quarter is mildly favourable to 484 and the full-block 375
advantage shrinks from +14 to +9. The stratified bound was made for 475 and
does not transfer to 484, which sits closer to the day-specific cliff (M5-C3
measured ESS17's drop after 484 on 2021-12-04). The 475-versus-484 comparison
on these 30 days was not measured.

## 5. What this means for freezing 375

- **375 is defensible as the train-block reference fixed level**, and 484 is
  not: 375 beats it on the 90-day mean, on the 4 representative proved days,
  and on both units.
- The defensible object is the **plateau 325-400 with 375 the sampled best**;
  375 versus 325 is not resolved. Freezing "375" is a choice inside a flat
  region, and any report must say so.
- 375 is a **seasonal compromise**, not a portable optimum: it wins 7-8 of 13
  months, loses to 484/493 in autumn-winter, and loses to 325 in three months.
  A state-dependent per-block policy could in principle exploit the monthly
  variation; whether it can is the M7 question, not answered here.
- 375 is the **reward comparison anchor**, not the target the policy must
  learn. A policy that deviates from 375 on a day where another level wins is
  not thereby wrong.

## 6. Untested

- `NOT_TESTED` — a proved-gap re-clear of the 90-day mean; only four days were
  re-cleared at 1e-6, and the other 86 carry the default 1% gap.
- `NOT_TESTED` — the 475 and 400 levels on the 90-day train block; the train
  scan carries 325 / 375 / 484 / 493 only.
- `NOT_TESTED` — the test block; all fitting and checking here is train and
  validation.
- `NOT_TESTED` — the joint four-coordinate search and a per-block declaration.
- `NOT_TESTED` — seasons outside the library; load dates are 2021-2022 and the
  price dates 2025, so no independent-generality claim is made.
- `BLOCKED` — a relative-1e-6 proof on the absolute-gap windows, by the pinned
  `MIPGapAbs = 0.001`; the economic tolerance is stated instead.

## 7. Artifacts and commands

- `tmp/m5c3/proven_gap_train4.json` — 40 proved day clears (5 arms x 2 units x 4
  days), per-record optimal and absolute-gap counts.
- `tmp/m5c3/scan_train90_c3.json` — the 30 new days x 4 levels x 2 units.
- `tmp/m5c3/scan_train90.json` — the merged 90-day block.
- `tmp/m5c3/proven_gap_train4.log`, `tmp/m5c3/scan_train90_c3.log` — run logs.

```
PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype" \
  output/runtime/load_market_20261113/Scripts/python.exe \
  reports/v8/prototype/m5c3_proven_gap.py --thetas 325,375,484 \
  --dates 2022-06-18,2021-11-29,2021-12-02,2022-06-12 \
  --out tmp/m5c3/proven_gap_train4.json --workers 6
```

```
PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype" \
  output/runtime/load_market_20261113/Scripts/python.exe \
  reports/v8/prototype/m5c2_scan.py \
  --dates "$(cat tmp/m5c3/train90_3.txt)" --levels 325,375,484,493 \
  --out tmp/m5c3/scan_train90_c3.json --workers 6
```

```
PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype" \
  output/runtime/load_market_20261113/Scripts/python.exe \
  reports/v8/prototype/m5c3_merge_scan.py \
  --chunks "tmp/m5c3/scan_train90_c*.json" --out tmp/m5c3/scan_train90.json
```

`python -m pytest tests/test_m5c3.py -q` → 10 passed (one new test covers a
non-default `--dates` set).
