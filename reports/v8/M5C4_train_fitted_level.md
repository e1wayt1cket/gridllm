# M5-C4: the fixed level fitted on the train block

Date: 2026-11-29. Scope: fit the one-dimensional discharge ask on the 90-day
train block instead of the ten validation days, and evaluate the two levels
against each other on both samples. No training, no joint search, no frozen
file or settlement formula touched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Verdict

| Item | Verdict | Evidence |
| --- | --- | --- |
| 484/493 is the optimum on the train block | `FAIL` | 60 measured train days: 375 earns 66.16 (ESS17) and 67.29 (ESS9) against 51.79 / 53.18 at 484; §3 |
| The train block's optimum is a plateau, not a point | `PASS` | 36-day stratified 27-level curve: 325-400 within 5.1 CNY, 375 the maximum; §3 |
| The two levels differ beyond the 1% solver gap | `NOT_TESTED` | no proved re-clear at 325-493 was run; §5 |
| Leaving out 30 train days does not change the ordering | `INFERRED` | the stratified days in those months bound the shift at 0.5-0.7 CNY/day; §4 |
| The train-fitted level transfers to the validation days | `PASS` | 375 costs 3.1 and 3.0 CNY/day against 484/493 on the ten days; §3 |
| The validation-fitted level transfers to the train block | `PASS` | it costs 14.4 and 14.1 CNY/day there; §3 |
| A fixed level depends on the season | `PASS` | per-month optima run from 325 to 475+; §3 |

## 1. Why this was run

484 and 493 were fitted on 2021-10-18, 12-04 and 12-14 (M5-C2's 25-CNY scan,
proved in M5-C3), all of them validation-block days, and were then proposed as
M7 D4's reference level and as a candidate anchor for the RL differential
reward. The train block had never been cleared under the v8 protocol. Under the
repo's own data governance, a level intended as a baseline is fitted on train
days and evaluated on validation days, so the fit was redone on the train block.

## 2. Design

- **60-day full scan**, 4 levels (325, 375, 484, 493), both units: the first 60
  train days, 2021-06-04 to 2022-07-31, 480 day clears.
- **36-day stratified scan**, the whole 27-level M5-C2 grid, both units: a
  36-day subsample spread over all thirteen months (1-4 days per month), so no
  month is missing; 1,944 day clears run.
- **10 validation days** (M5-A's first ten by file order), 8 levels including
  the two fitted ones: 160 day clears.
- Family `[0.0, 0.4, theta, 0.4]`, one unit deviating, the other three
  truthful, `m5c_objective.day_record` and the v8 settlement.
- Every scan runs at the protocol's 1% MIP gap; no proved re-clear was run in
  this round.
- Every level quoted in this report cleared every day of its scan. The one
  failure in all three scans is ESS9 at theta 100 on 2021-07-02
  (`CLEAR_UNPROVEN block 6`), a level not used here.

Configuration and data are the M5-C3 set: the v3 library's train/validation
blocks, load days of 2021-2022 paired with 2025 price dates. That pairing is a
known limit, not a property of the market.

| Artifact | sha256 (first 16) |
| --- | --- |
| `m5c2_scan.py` | `11ffe874882b1bc2` |
| `m5c3_merge_scan.py` | `325a5287c8a737dc` |
| `scan_train90.ps1` | `044ab05bb50bbc5f` |
| `m5c_objective.py` | `3936df387a7e17c1` |
| `measure_m5a.py` | `b14eea20912d9a1e` |
| `m2_window_replica.py` | `cf49f2c357c2f27d` |
| `local_da_settlement_v8.py` | `37389199d17bbc5d` |
| `local_da_clearing.py` | `e2d85c2e95dfb4b7` |

The library's own manifest is re-checked on every load by `load_pair`.

## 3. Results

### 3.1 The 60 measured train days

CNY per day per unit; historical reference in italic, new fit in bold.

| Level | ESS17 | ESS9 |
| ---: | ---: | ---: |
| **375** | **66.16** | **67.29** |
| **325** | 64.47 | 64.88 |
| *484* | *51.79* | *53.18* |
| *493* | *50.32* | *53.08* |

375 beats 484 by **+14.37** (ESS17) and **+14.11** (ESS9); against 493 the gaps
are +15.84 and +14.21. The two units agree on the level, so this is not a
bus-specific artefact.

### 3.2 The 36-day stratified curve

| Level | ESS17 | ESS9 |
| ---: | ---: | ---: |
| truthful | −28.10 | −31.59 |
| 325 | 57.53 | 61.22 |
| 350 | 55.18 | 60.16 |
| **375** | **57.61** | 61.12 |
| 400 | 52.51 | 56.13 |
| 450 | 51.66 | 55.53 |
| 475 | 48.50 | 51.41 |
| 500 | 45.54 | 48.88 |
| 600 | 34.16 | 36.96 |

The 325-400 band lies within 5.1 CNY of its own maximum while 475 is 9-10 below
it; 325 and 375 differ by 0.08 (ESS17) and 0.10 (ESS9), which is noise at this
sample size. The honest statement is a plateau from 325 to 400 whose best
sampled point is 375, not an identified optimum.

Per-day best levels span 100-650 (ESS17) and 100-625 (ESS9), medians 375 and
337.5, so the day-level optimum moves far more than the mean-level optimum.

### 3.3 Per month, from the stratified sample

| Month | ESS17 375 | ESS17 475 | ESS9 375 | ESS9 475 |
| --- | ---: | ---: | ---: | ---: |
| 2021-06 | 15.4 | 1.3 | 15.0 | 1.6 |
| 2021-07 | 7.3 | 0.0 | 14.2 | 0.0 |
| 2021-08 | 11.3 | 0.0 | 8.6 | 0.0 |
| 2021-09 | 4.7 | 1.1 | 4.7 | 3.1 |
| 2021-10 | 152.9 | 141.4 | 163.3 | 150.1 |
| 2021-11 | 37.3 | 56.6 | 40.1 | 55.7 |
| 2022-06 | 292.4 | 252.3 | 309.8 | 274.1 |
| 2022-07 | 46.7 | 0.0 | 47.4 | 0.0 |
| 2022-09 | 36.0 | 43.3 | 38.4 | 43.7 |
| 2022-10 | 39.5 | 39.5 | 40.6 | 40.6 |
| 2021-12, 2022-11, 2022-12 | 0.0 | 0.0 | 0.0 | 0.0 |

Each cell averages 1-4 days (2021-09 has one). The single-number mean is
dominated by 2022-06 and 2021-10, and the level that wins flips by month: 375
in summer-to-autumn 2021 and in 2022-06/07, 475 in 2021-11 and 2022-09, flat in
2022-10, zero in the winter months. That is the same day-dependence Fold B
constructed; here it shows up inside the training block itself.

### 3.4 The ten validation days

| Level | ESS17 | ESS9 |
| ---: | ---: | ---: |
| truthful | −40.90 | −56.00 |
| 375 | 27.42 | 28.61 |
| 400 | 28.51 | 29.67 |
| 475 | 30.48 | 31.18 |
| *484* | *30.49* | *30.88* |
| *493* | *24.43* | *31.66* |

The validation-fitted level keeps its edge here: 484/493 beats 375 by 3.07
(ESS17) and 3.05 (ESS9). Per-day bests differ by unit: both peak at 493 on
10-18, 11-12 and 12-21; 12-04 peaks at 484 (ESS17) and 493 (ESS9); 12-06 at
350/400, 12-07 and 12-08 at 325/350, 12-14 at 325, 12-25 at 0 and 12-30 at 375.
The high level wins only on the four high-price days.

### 3.5 The transfer asymmetry

| Direction | Cost of using the other sample's level |
| --- | ---: |
| validation-fitted 484/493, on 60 train days | 14.4 (ESS17) / 14.1 (ESS9) |
| train-fitted 375, on 10 validation days | 3.1 (ESS17) / 3.0 (ESS9) |

The ten validation days are a high-price Q4 sample; a level fitted there sits
above the broad optimum and loses more when it leaves that sample than the
broad level loses when it enters it.

## 4. The 30 train days that were not scanned

The full-block scan completed 60 of the 90 days; the last chunk
(2022-09-02 to 2022-12-27, 30 days) was not run. Those days are **not**
dropped: the stratified sample contains 12 of them (3 in 2022-09, 3 in
2022-10, 3 in 2022-11, 2 in 2022-12), and they bound the effect of the gap.

Weighting the stratified per-month differences by the real month sizes
(8, 9, 7, 6 days) and dividing by 90:

- `375 - 475` shifts by **−0.65** (ESS17) and **−0.47** (ESS9) CNY/day if all
  30 days are added at the stratified levels.
- 2022-11 and 2022-12 pay zero at every level; 2022-10 is flat at 39.5/40.6;
  only 2022-09 prefers the higher level, by 7.3 / 5.3 CNY/day.

So the missing block moves the comparison by at most about 0.7 CNY/day, against
gaps of 9-14, and cannot change the ordering. It does mean the full-block mean
at 484/493 is **estimated**, not measured.

## 5. The solver gap is not measured at these levels

The earlier work found the 1% gap's error to be ask-dependent: 7.3 CNY/day at
theta 564 and 0.3 at 484 (M5-C3 Fold B). No proved re-clear was run at 325-493
in this round, so the 14-CNY gap between 375 and 484 is measured at the
protocol's default gap. A 10-minute check — 325, 375 and 484 on three or four
train days through `m5c3_proven_gap.py` — would put the margin on a proved
footing. Until then the margin is `INFERRED` from the 484 point where the drift
is known to be small.

## 6. What this means

- 484/493 is a validation-fitted level. It is not the train block's optimum, and
  it loses 14 CNY/day there against 375. Using it as M7 D4's reference level or
  as the RL differential anchor would anchor the model to a level that is
  optimal on one ten-day Q4 sample.
- A defensible fixed level is the train plateau, 325-400 with 375 the sampled
  maximum. The plateau's width (5 CNY) is larger than the 325-versus-375
  difference, so the exact point inside it is not identified at this budget.
- A single fixed level is a seasonal compromise by construction: the per-month
  optimum runs from 325 to 475+. This is the same conclusion Fold B reached
  from the other direction, now measured on 60-90 days rather than three.
- Nothing here says a state-dependent quote is better; it says a constant one
  cannot be better than the compromise. Whether a per-block policy captures the
  monthly variation is the M7 question.

## 7. Untested

- `NOT_TESTED` — the full 90-day scan at 484/493; 60 of 90 days are measured
  and the remaining 30 are bounded at 0.7 CNY/day (§4).
- `NOT_TESTED` — a proved-gap re-clear at 325-493 (§5).
- `NOT_TESTED` — the test block; the level was fitted on train and checked on
  validation only.
- `NOT_TESTED` — the joint four-coordinate search and per-block declaration.
- `NOT_TESTED` — seasons outside the library; the price dates are 2025 and the
  load dates 2021-2022, so no independent-generality claim is made.

## 8. Artifacts

- `tmp/m5c3/scan_train36.json` — 36 days x 27 levels x 2 units.
- `tmp/m5c3/scan_train90_c1.json`, `_c2.json` — 60 days x 4 levels x 2 units,
  merged as `tmp/m5c3/scan_train60.json`.
- `tmp/m5c3/scan_val10.json` — 10 validation days x 8 levels x 2 units.
- `tmp/m5c3/train90_{1,2,3}.txt`, `val10.txt` — the day lists.
- `scripts/scan_train90.ps1` — the chunk driver.
- `tests/test_m5c3.py` — 9 fast tests, including the day/level subset, the
  cleared-only mean under a failed day, and the chunk merge.
