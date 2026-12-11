# M5-C2 handoff: the one-dimensional scan and the recorded clearing failure

Date: 2026-11-26. Scope: the deterministic one-dimensional discharge-ask scan
and the root cause of the recorded `PRICE_SOLVE_FAILED` window. The CEM/CMA-ES
one-dimensional runs and the three-fold holdout are not started. No training was
launched. No frozen file, settlement formula, quote map, deviation weight or v8
clearing band was touched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Status

| Item | Verdict | Evidence |
| --- | --- | --- |
| Grid scan, ESS17 and ESS9, three days | `PASS` | 162 day-clears, zero failures; `tmp/m5c2/scan.json` |
| Control reproduction at 400 | `PASS` | scan rows equal M5-C's controls to the last digit: ESS17 7.3045 / 255.287 / 0.0, ESS9 7.26 / 264.56 / 0.0 |
| `PRICE_SOLVE_FAILED` root cause | `PASS` | reproduced twice, classified, regression-tested; `tmp/m5c2/failure_probe.json` |
| CEM/CMA-ES one-dimensional pilot | `NOT_TESTED` | not started |
| Three-fold holdout | `NOT_TESTED` | depends on the optimizer |
| ESS17 −46.3 CNY/day residual | `BLOCKED` | unchanged from M5-C; still unattributed |
| Proven-gap re-clear of the new peak | `NOT_TESTED` | the scan runs at the protocol's default MIP gap |

**The scan corrects M5-C's headline.** M5-C sampled the fixed ask at 100-CNY
steps (200, 300, 400, 500, 600, 700) and concluded the curve "peaks at 400 on
every day for both units". At 25-CNY resolution the peak is **475** on the
three-day mean, and the per-day peaks are **575 / 475 / 325** (the last is a
refusal to trade, not a trade). The 400 level is 9.3 CNY/day below 475 for
ESS17 and 7.4 below for ESS9. The M5-C conclusion that the truthful quote is
dominated still stands; its location of the best fixed level does not.

## 1. The one-dimensional family

Only the discharge ask moves:

```
quote = [charge_price, charge_quantity, discharge_ask, discharge_quantity]
      = [0.0,          0.4,              theta,        0.4]
```

The three fixed entries are the 400-CNY control arm's values, measured in
M5-C; the other three units stay truthful. `theta` runs over the declared grid:

```
0, 50, ..., 300, 325, ..., 700, 900, 1200, 1499, 1500   (27 levels)
```

The 500-700 region is scanned at 25-CNY steps as well, so the peak is not
hidden between grid points. 700 is the scan's range, not a rule limit;
900-1500 are legality tests, not candidate strategies.

## 2. The scan result

Payoffs are CNY per day per unit, under the v8 settlement. The full per-point
record is in `tmp/m5c2/scan.json`.

### 2.1 ESS17

| ask | 2021-10-18 | 2021-12-04 | 2021-12-14 | mean |
| --- | --- | --- | --- | --- |
| 0 (truthful) | −43.4 | 144.9 | −111.3 | −3.3 |
| 300 | −34.5 | 217.0 | −0.0 | 60.8 |
| 350 | −11.4 | 247.0 | 0.0 | 78.5 |
| 400 | 7.3 | 255.3 | 0.0 | 87.5 |
| 425 | 16.6 | 258.3 | 0.0 | 91.6 |
| 450 | 20.9 | 262.1 | 0.0 | 94.3 |
| **475** | **23.9** | **266.5** | **0.0** | **96.8** |
| 500 | 26.5 | 106.8 | 0.0 | 44.4 |
| 525 | 33.3 | 0.0 | 0.0 | 11.1 |
| 575 | 40.9 | 0.0 | 0.0 | 13.6 |
| 600 | 2.7 | 0.0 | 0.0 | 0.9 |
| 625–1500 | 0.0 | 0.0 | 0.0 | 0.0 |

Per-day best grid level: 10-18 at 575 (40.9), 12-04 at 475 (266.5), 12-14 a
tie of zeros from 325 upward. Three-day best: 475 (96.8).

### 2.2 ESS9 (independent replication)

| ask | 2021-10-18 | 2021-12-04 | 2021-12-14 | mean |
| --- | --- | --- | --- | --- |
| 0 (truthful) | −45.6 | 128.2 | −157.7 | −25.0 |
| 300 | −27.3 | 204.5 | 0.0 | 59.1 |
| 400 | 7.3 | 264.6 | 0.0 | 90.6 |
| 450 | 19.9 | 268.4 | 0.0 | 96.1 |
| **475** | **23.7** | **270.4** | **0.0** | **98.0** |
| 500 | 28.6 | 130.8 | 0.0 | 53.1 |
| 575 | 41.0 | 0.0 | 0.0 | 13.7 |
| 625–1500 | 0.0 | 0.0 | 0.0 | 0.0 |

Per-day best: 10-18 at 575 (41.0), 12-04 at 475 (270.4), 12-14 a tie of zeros
from 300 upward. Three-day best: 475 (98.0). The two units agree on the shape,
the peak location and the magnitude, so the result is not an ESS17 artifact.

### 2.3 What the curve is not

- It is **not unimodal in the mean**. 12-04 collapses from 266.5 at 475 to
  106.8 at 500 and to zero at 525, when the ask crosses the nodal prices it was
  selling into; 10-18 keeps rising to 575 and collapses at 600. The mean dips
  to 44.4 at 500, rises to 13.6 at 575 and is zero above 600. The three-day
  peak at 475 is a compromise between two different cliffs, not a smooth
  optimum.
- The 12-14 zeros are **no trade**: SOC stays 0.500 → 0.500, wear is 0.0,
  discharge is 0.0. The day's "gain" is the avoidance of the truthful −111.3,
  not a profitable dispatch.
- The 10-18 gain at 575 (40.9) comes from selling 0.210 MWh into the high-price
  periods, not from refusing to sell.
- **Fill rate is small at every profitable level.** At 475 the discharge fill
  rate is 2.6% on 10-18 and 6.1% on 12-04 (0.252 and 0.589 MWh traded against
  9.6 MWh declared). The ask, not the quantity, is the binding lever in this
  family; the quantity leg stays at the control's 0.4 MW.
- **The offline gap stays large.** At 475 the day payoffs are below the
  perfect-foresight upper bound by 148.8 / 64.6 / 27.7 (ESS17) and 150.5 / 60.8
  / 27.7 (ESS9). The fixed ask captures a small part of the day's opportunity.
- **The 600–1500 arm declares and never trades.** At 625 and above the
  discharge leg declares 9.6 MWh and trades 1.8e-10 MWh or less; at 900 and
  1500 it trades at machine zero. This is the M5-A legality result, not a
  revenue path.

### 2.4 The numerical caveat

Every scan day clears, but many blocks are gap-certified rather than proven:
`gap_blocks` is 19-24 of 24 at 475 (ESS17 24/22/19, ESS9 22/22/21) because the
protocol's default `gap_tolerance` is 0.01. M5-C's proven-gap probe kept the
400 arm's 10-18 value at +7.30 and moved truthful from −43.4 to −52.1. The
475-versus-400 margin is +9.3 (ESS17) and +7.4 (ESS9) on the mean, which is the
same order as that re-clear drift. **The 475 peak must be re-cleared at a
proven gap before it is called an improvement over 400.** The scan establishes
the shape and the order of magnitude, not the last few CNY.

## 3. The recorded `PRICE_SOLVE_FAILED`

### 3.1 The vector's meaning

The entry order is the one the clearing consumes,
`local_da_days.window_day`:

```python
charge_price, charge_quantity, discharge_price, discharge_quantity = quotes.get(...)
```

The recorded candidate is therefore:

| entry | value | meaning |
| --- | --- | --- |
| `quote[0]` | 111.4087 | charge ask, CNY/MWh |
| `quote[1]` | 0.341364 | charge quantity, MW |
| `quote[2]` | 428.1791 | discharge ask, CNY/MWh |
| `quote[3]` | 0.302909 | discharge quantity, MW |

It failed on 2021-10-18 at block 17 with `PRICE_SOLVE_FAILED`; the same day's
12-04 leg cleared. The failure is reproducible: two independent replays give
the same exact objective to the last digit and the same pricing status.

### 3.2 What the two solves say

The window is 20 periods (blocks are 4 committed periods; block 17 is periods
68-87). The main clearing and the direction-fixed pricing model were rebuilt
directly so both records survive.

| Quantity | Exact dispatch | Direction-fixed pricing |
| --- | --- | --- |
| solver status | 2 (`OPTIMAL`) | 13 (`SUBOPTIMAL`) |
| solution count | 2 | 1 |
| objective, CNY | 5868.977662 | 5868.978193 |
| optimality gap | 6.8e-9 | not a MIP |
| LMP vector present | — | yes |
| cone violation | — | −1.87e-7 (feasible) |
| simultaneous charge/discharge | 0 | 0 |

The pricing objective differs from the exact one by **5.31e-4 CNY**, against
`clear_window`'s own acceptance tolerance of `max(0.01, |obj| * 1e-6) = 0.01`.
The barrier log shows the pricing run stopping at 51 iterations with primal
residual 1.62e-3 and dual 1.41e-4, and the retry at `BarQCPConvTol = 1e-7`
stopping at 56 iterations with primal residual 2.20e-3. Both runs end
`Sub-optimal termination`. The run that follows each sub-optimal termination —
the KKT solve that extracts QCP duals — reaches the exact optimum, but the
model's status stays `SUBOPTIMAL`.

### 3.3 The failure is a knife edge

The same window clears when only the declared charge quantity moves, and the
entering state can be identical:

| charge quantity | entering SOC, block 17 | pricing status | failure |
| --- | --- | --- | --- |
| 0.3413639677 (recorded) | ESS17 0.405152, ESS27 0.107581 | 13 | `PRICE_SOLVE_FAILED` |
| 0.3412 | ESS17 0.405152, ESS27 0.107581 | 2 | clears |
| 0.3413 | ESS17 0.405152, ESS27 0.100000 | 2 | clears |
| 0.34136 | ESS17 0.405152, ESS27 0.100000 | 2 | clears |
| 0.30 / 0.31 / 0.32 / 0.33 / 0.34 | differing | 2 | clears |

The 0.3412 row is the sharpest evidence: the carried SOC is identical to the
failure's, and the only difference is a 1.6e-4 MW quantity bound. Changing the
discharge ask to 400, 450 or 500 also clears. So the failure is not an
infeasible quote, not a SOC or power coupling, and not the charge-leg pricing;
it is the barrier's certification on one window's coefficients.

### 3.4 Classification

**Node-price solve, numerical certification** (the brief's causes 2 and 4), not
the main clearing and not a modelling coupling. The exact dispatch is optimal,
the two legs are exclusive, the cone is feasible, and the price vector exists
and is inside the tolerance. `clear_window` fails the window because it requires
`pricing["optimal"]`, and `SUBOPTIMAL` is not `OPTIMAL`.

**Consequence:** a legal, physically feasible quote can make the environment
report a false `PRICE_SOLVE_FAILED`. The economic check that follows the status
check — objective difference against tolerance — would have passed. The
failure is not recoverable inside the optimizer without either changing the
frozen clearing gate or accepting a partial day, and the brief forbids both.

The pinned clearing gate must not be edited to make this pass. If the formal
optimizer reaches such a window in the one-dimensional family, the candidate
stays invalid under the strict rule and the window is reported; the scan found
no such window in 162 day-clears, so the one-dimensional family is expected to
be unaffected.

## 4. What the optimizer stage must reproduce

The fixed controls for CEM and CMA-ES are exactly this scan's family:
`[0.0, 0.4, theta, 0.4]`, other units truthful, same three days, same
settlement. The objective is the mean settled payoff over the training days,
with any failed day scoring `FAILURE_VALUE = -1e6`.

Benchmarks the optimizer must beat or fail against:

| Unit | Truthful mean | 400 mean | 475 mean | Per-day best |
| --- | --- | --- | --- | --- |
| ESS17 | −3.3 | 87.5 | 96.8 | 40.9 / 266.5 / 0.0 |
| ESS9 | −25.0 | 90.6 | 98.0 | 41.0 / 270.4 / 0.0 |

The three folds change the training mean. Fold A trains on 10-18 and 12-04, so
the 475 training mean is `(23.9 + 266.5) / 2 = 145.2` for ESS17 and
`(23.7 + 270.4) / 2 = 147.1` for ESS9; the held-out day is 12-14, whose best is
0.0. Fold B trains on 10-18 and 12-14 (mean 12.0 / 11.9) and holds out 12-04.
Fold C trains on 12-04 and 12-14 (mean 133.3 / 135.2) and holds out 10-18.

The existing `m5c_optimizers.cem` and `cmaes` are dimension-agnostic and need no
change; a one-dimensional driver maps the unit interval to `[0, 1500]` and
calls the same objective. The pilot is population 16, 20 generations, fold A,
4 workers; the formal run is population 32, 50 generations, 4 workers (6 only
after the pilot confirms the host is stable). The two day-clears per candidate
mean about 12 s per candidate serially; 1600 evaluations per arm is roughly
3.6 h per arm at 4 workers, and nine arms is 30+ hours. Checkpoint per
generation and resume.

## 5. `BLOCKED` and `NOT_TESTED`

- `BLOCKED` — ESS17's −46.3 CNY/day residual. Unchanged from M5-C: a v7
  candidate-007 round-3 inference that the handoff itself says was never
  measured, not reproducible on these objects.
- `NOT_TESTED` — whether CEM or CMA-ES finds 475. Not started.
- `NOT_TESTED` — held-out-day revenue under the three folds. Depends on the
  optimizer.
- `NOT_TESTED` — the 475 peak at a proven MIP gap. The scan runs at the
  protocol default 0.01; the margin over 400 is the same order as the known
  re-clear drift.
- `NOT_TESTED` — consumer and generator incidence of the withheld sales. The
  arm-level ledgers were not stored; only the participant payoff is measured.
- `NOT_TESTED` — cross-season generality. Three days, one quarter, one
  declaration structure.

## 6. Files, commands and artifacts

New:

- `reports/v8/prototype/m5c2_scan.py` — the grid, the pool and the summary.
- `reports/v8/prototype/m5c2_failure_probe.py` — the replay, the two direct
  solves, the variant scan and the classification.
- `tests/test_m5c2_scan.py` — grid, quote mapping, summary and the slow 400
  reproduction (5 fast, 1 slow).
- `tests/test_m5c2_failure_probe.py` — record sanitization and the slow
  certification regression (1 fast, 2 slow).

Commands:

```
PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype" \
  output/runtime/load_market_20261113/Scripts/python.exe \
  reports/v8/prototype/m5c2_scan.py --workers 4
PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype" \
  output/runtime/load_market_20261113/Scripts/python.exe \
  reports/v8/prototype/m5c2_failure_probe.py
python -m pytest tests/test_m5c2_scan.py tests/test_m5c2_failure_probe.py -q
python -m pytest tests/test_m5c2_scan.py tests/test_m5c2_failure_probe.py -q -m slow
```

The first test command prints 5 passed, 3 deselected; the second prints
3 passed, 5 deselected. Slow tests take about 51 s.

Artifacts in `tmp/m5c2/` (not committed): `scan.json`, `failure_probe.json`,
`logs/*_exact.log`, `logs/*_pricing.log`.

Frozen state: `python src/make_formal_training_manifests.py --check` returns
`ok: true`, `problems: []`, five checks true, `git_drift: true` (the live
manifest is the uncommitted candidate-009 working tree, as before). No frozen
file was edited.

## 7. The correction M5-C needs

M5-C's memory and report say the fixed-ask curve "is unimodal and peaks at 400
on every day for both units". That was an artifact of the 100-CNY control grid.
The 25-CNY scan shows per-day peaks at 575 / 475 / ~300 and a three-day peak at
475, with a cliff at 500 on 12-04 and a second bump at 575 on 10-18. The
qualitative claim — the truthful quote is not an equilibrium and a fixed ask
well above it is non-negative on every measured day — survives. The peak
location and the 400 recommendation do not. The M7 D4 decision should use 475,
not 400, as the reference fixed level, after a proven-gap re-clear.
