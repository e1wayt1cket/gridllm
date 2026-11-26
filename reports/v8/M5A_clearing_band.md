# M5-A: the clearing band under 第四十五条

Date: 2026-11-26. Scope: widen the clearing's declaration interval from the
research band `[0, 600]` to the rule's `[0, 1500]`, prove nothing else moved,
and re-measure the ten validation days. No training was launched, and the
actor, critic, deviation weight, quote map, economic benchmarks and settlement
order are untouched.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. Verdict

**PASS** for the extension and **BLOCKED** for its use on this sample.

* `PASS` — the clearing accepts `[0, 1500]`; every arm legal under the old band
  clears identically to the old environment, down to the last digit; the ten
  measured days reproduce the M4 record exactly.
* The ten days trade **zero** energy at an ask above 600. The band was not the
  binding constraint on this sample: the days' own nodal prices, net of the
  100 CNY/MWh wear the clearing charges, stop at about 600 on the single best
  day and below it on the other nine. A tail quote is now legal admission to a
  market that does not bid that high (`PASS` on "no longer truncated",
  `PASS` on "not traded", and neither is a regression).
* `BLOCKED` — the dynamic daily bands of `第四十一条（六）` and `第一百七十六条`
  are still unpublished in this repository (M4 §9 item 1). A published band
  would move the acceptance ceiling this sample cannot observe.

## 1. What changed

| File | Change | Why |
| --- | --- | --- |
| `src/local_da_days_v8.py` (new) | `CLEARING_BID_BAND_CNY_MWH = (0, 1500)` and `window_day_v8`, which delegates to the frozen `window_day` and replaces only `bid_price_lower/upper` | The only place a v8 quote above 600 met a refusal |
| `tests/test_local_da_band_v8.py` (new) | 7 tests | Boundary, entry into the dispatch, supply still binding, settlement untouched, ten-day clear |
| `reports/v8/prototype/measure_m5a.py` (new) | Ten-day arm sweep and the band diff | The regression evidence |
| `reports/v8/M5A_clearing_band.md` (new) | This report | — |

Nothing frozen was edited. The live code manifest's 33 `source_sha256` entries
still hash to their pinned values (`V7_candidate_009`), which is the check
`--check` runs:

```
python - <<'PY'  # sha256 of src/<name> against formal_training_code_manifest.json
pinned sources mismatched: none | pinned count: 33
PY
```

## 2. Where a 600 lived, and what each one is

The brief's five concepts stay separate; only the second was changed.

| Site | Concept | Value | Handling |
| --- | --- | --- | --- |
| `da_quote_map_v8.LEGAL_CEILING` | quote legal ceiling (what a policy may post) | 1500 | untouched; the tail still saturates to 1499.3 |
| `DayAheadInput.bid_price_lower/upper`, set by `local_da_days.window_day` | **clearing acceptance interval** (what the market accepts a declaration in) | 0, 600 | **changed on the v8 path**; see §2.1 |
| `local_da_clearing.ClearingModel` | clearing price/acceptance range | none — the ask and the wear enter the objective as coefficients, and no price is clipped | untouched; there was no 600 here |
| `local_da_settlement_v8.NODAL_LOW/HIGH` | nodal settlement boundary | 200, 1500 | untouched |
| `local_da_settlement_v8.SECONDARY_LOW/HIGH` | secondary limit on the 96-point mean | 234.6, 547.4 | untouched |
| `local_da_clearing` settlement order (clamp → unify → secondary → ratio) | — | — | untouched; a test reads the band is not an input |
| `local_da_candidate.py` `stress_cases` | a screening stress quote | 600 | untouched: a declared test value, not a band |
| `da_market.py` `stress_cases`, `llm.py` prompt | retired standalone engine's own scenarios and a prompt string | 600 | untouched: not the local day-ahead market |
| `run_local_da.py` | the dev CLI's day declaration, documented as a research interval | 0, 600 | frozen and outside the training path; left as-is |
| `wholesale_price`/`synthetic_scenarios` `price_cap` | the external price series' clip | 1000 | untouched: a different object |

### 2.1 The one change

`local_da_days.window_day` passes `0., 600.` positionally into
`DayAheadInput`, and `validate_day` refuses any bid outside it. That refusal is
what a 900 ask hit:

```
$ python tmp/m5a_probe.py     # one window of 2021-12-04, all four units at 900
reproduced: Bid price is outside the declared research interval
```

The frozen builder keeps 600 because every v7 run was produced against it. The
v8 path declares the rule's band on the same window instead of re-deriving it:

```python
def window_day_v8(pair, t_start, t_end, *, soc, quotes):
    day = window_day(pair, t_start, t_end, soc=soc, quotes=quotes)
    lower, upper = CLEARING_BID_BAND_CNY_MWH
    return replace(day, bid_price_lower=lower, bid_price_upper=upper)
```

`CLEARING_BID_BAND_CNY_MWH` is its own constant, not an alias of the map's
ceiling: the map bounds what a policy posts, the band bounds what the clearing
accepts. A test holds the two numbers equal so a future divergence fails
loudly instead of propagating.

## 3. Tests

| Test | Holds |
| --- | --- |
| `test_the_band_endpoints_are_accepted_and_the_outside_is_refused` | 0, 200, 600, 900, 1200, 1499, 1500 validate; −0.01, 1500.01, 2000 raise |
| `test_the_band_matches_the_quote_map_ceiling` | the acceptance band and `LEGAL_CEILING` agree |
| `test_the_v8_window_differs_from_the_frozen_one_only_in_the_band` | the frozen window still declares 600; the v8 window 1500; network and load curves identical |
| `test_an_ask_above_600_enters_the_dispatch_and_a_closed_market_leaves_it_idle` | a 900 ask is dispatched against a 1200 gateway and idle against a 300 one |
| `test_the_gateway_still_serves_a_load_the_tail_ask_cannot_reach` | with every ask at 1500 and an external price of 300, the gateway carries the whole load: a legal declaration is not an award |
| `test_the_settlement_series_does_not_read_the_band` | the unified series, the post-limit nodal prices and the secondary verdict are identical for a 600 and a 1500 window |
| `test_every_measured_validation_day_clears_under_the_rule_band` (`slow`) | the protocol's rolling walk, truthful quotes, 24 windows per block, on all ten days: no failure |

```
python -m pytest tests/test_da_quote_map_v8.py tests/test_rl_spec_v8.py \
  tests/test_local_da_benchmark_v8.py tests/test_local_da_settlement_v8.py \
  tests/test_local_da_band_v8.py -q
→ 40 passed, 2 deselected, 17 warnings in 7.80s

python -m pytest tests/test_da_quote_map_v8.py ... -m slow     # the ten-day walk
→ 1 passed, 6 deselected in 348.03s

python -m pytest tests/test_local_da_market.py tests/test_local_da_env_v7.py \
  tests/test_local_da_v7_days.py tests/test_local_da_env_v7_probe.py \
  tests/test_da_quote_map_v5.py tests/test_da_quote_mapping.py -q
→ 65 passed, 17 warnings in 59.49s
```

The existing secondary-limit and settlement suites are in the first command's
40 and pass unchanged. What they cover is the prose loop; whether the trigger
path fires on a real day remains `NOT_TESTED` (§6) because the ten days never
leave `[234.6, 547.4]`.

## 4. Ten-day regression, truthful arm

The v8 window with the truthful vector reproduces the M4 record for every day:
LMP mean, unified mean, clamp count, cleared charge and discharge, and the
fleet's settled payoff agree to 1e-9.

```
python - <<'PY'   # tmp/m5a/v8_truthful.json against tmp/m4_validation.json
differences vs M4: none, all ten days identical to 1e-9
PY
```

| Day | LMP mean | LMP max | Unified mean | Clamped periods | Secondary | Fleet payoff |
| --- | --- | --- | --- | --- | --- | --- |
| 2021-10-18 | 413.1 | 727.2 | 410.9 | 0 | no | −182 |
| 2021-11-12 | 366.4 | 650.6 | 361.5 | 0 | no | −373 |
| 2021-12-04 | 366.6 | 641.3 | 375.1 | 7 | no | +551 |
| 2021-12-06 | 368.6 | 706.3 | 369.7 | 5 | no | −452 |
| 2021-12-07 | 324.6 | 419.2 | 339.8 | 19 | no | −452 |
| 2021-12-08 | 307.2 | 423.9 | 325.2 | 22 | no | −415 |
| 2021-12-14 | 212.1 | 428.1 | 284.4 | 50 | no | −560 |
| 2021-12-21 | 203.2 | 339.6 | 247.9 | 38 | no | −235 |
| 2021-12-25 | 329.0 | 420.2 | 337.2 | 7 | no | +482 |
| 2021-12-30 | 316.0 | 598.3 | 324.9 | 10 | no | −397 |
| **fleet total** | | | | 158 | 0/10 | **−2033** |

"Clamped periods" is the count of clamped bus-periods over 33, so it is a
lower bound on the number of periods with any bus below 200; the day has 96.
No bus exceeded 1500 on any day, and no day's unified mean left the secondary
band.

## 5. The 600–1500 band: offered, traded, rate

Ten days, one static quote per arm, `ess17_*` deviating one unit and `all_*`
the fleet. Offered is the declared quantity over the day (0.4 MW × 96 × 0.25 h
= 9.6 MWh per unit); traded is that unit's cleared energy.

| Arm | Discharge | Charge | Fleet payoff | Tail offered | Tail traded | Rate |
| --- | --- | --- | --- | --- | --- | --- |
| truthful | 35.53 | 14.16 | −2033.3 | 0.0 | 0.0 | — |
| ess17_600 | 28.25 | 12.50 | −1487.8 | 0.0 | 0.0 | — |
| ess17_700 | 28.22 | 12.48 | −1494.8 | 96.0 | 0.0 | 0.0000% |
| ess17_900 | 28.32 | 12.59 | −1493.5 | 96.0 | 0.0 | 0.0000% |
| ess17_1200 | 28.33 | 12.60 | −1472.4 | 96.0 | 0.0 | 0.0000% |
| ess17_1499 | 28.22 | 12.47 | −1497.8 | 96.0 | 0.0 | 0.0000% |
| ess17_1500 | 28.39 | 12.67 | −1494.5 | 96.0 | 0.0 | 0.0000% |
| all_900 | 0.02 | 0.00 | +9.0 | 384.0 | 0.017 | 0.0043% |
| all_1500 | 0.02 | 0.00 | +17.3 | 384.0 | 0.017 | 0.0043% |
| pair_200_900 | 0.02 | 15.68 | −1213.2 | 384.0 | 0.017 | 0.0043% |

MWh. The 0.017 MWh in the last three rows is solver residue (≤2e-4 MW), not an
award; every tail trade on these ten days is zero.

**Why zero.** The clearing prices a discharge at `ask + degradation`
(`local_da_clearing.ClearingModel`), i.e. 100 CNY/MWh above the ask, so a unit
is dispatched only where the price at *its own bus* exceeds `ask + 100`. ESS17's
bus peaks at 699.7 on 2021-10-18 and 651.9 on 2021-12-06; the other eight days
never reach 620. The measured boundary, on the two highest days:

| Day | ESS17's bus max (truthful) | ask 590 | ask 600 | ask 620 |
| --- | --- | --- | --- | --- |
| 2021-10-18 | 699.7 | 0.126 MWh | 0.012 MWh | 0 |
| 2021-12-06 | 651.9 | 0 | 0 | 0 |

So the old 600 band sat at the very top of what these ten days can pay, and the
(600, 620] slice it truncated on one day is worth 0.012 MWh. The extension is
required by `第四十五条` and closes a real interface gap; it is not a source of
volume on this sample. Throughput belongs to the day's price level, which the
next round's policy work cannot change either.

## 6. Old against new

| Case | Frozen band (0–600) | v8 band (0–1500) |
| --- | --- | --- |
| truth arm | clears | identical, 1e-9 |
| ess17_600 | clears | identical: max abs charge/discharge difference 0.0 MW over ten days, payoff difference 0.0 |
| every tail arm (700, 900, 1200, 1499, 1500, all_900, all_1500, pair_200_900) | `refused at block 0: Bid price is outside the declared research interval`, all ten days | clears, zero tail volume |

```
python - <<'PY'   # legacy_ess17_600.json against v8_ess17_mid.json (600 arm)
600-arm legacy vs v8 differences: none, identical
PY
```

## 7. Blocked and untested

* **`BLOCKED` — dynamic daily bands.** `第四十一条（六）` and `第一百七十六条`
  publish the day's band; the repository holds no such series (M4 §9). A
  published band could lift the acceptance ceiling above what this sample
  shows, and no test can stand in for it.
* **`BLOCKED` — the v7 training environment keeps 0–600.** The frozen
  `rl_da_env` builds its windows with `window_day`, so a trained v8 policy's
  tail actions still reach the clearing only after the training environment is
  built on `window_day_v8`. That is a protocol change and belongs to M5-B, not
  here.
* **`NOT_TESTED` — the secondary limit's trigger path on a real day.** The ten
  days never leave `[234.6, 547.4]`; only the synthetic tests of
  `tests/test_local_da_settlement_v8.py` exercise the replace-and-scale branch.
  Nothing in this round claims otherwise.
* **`NOT_TESTED` — a tail trade under the settlement clamp.** Zero tail volume
  means no day in the sample can show what a price above 600 does to the
  unified series or the clamp; the settlement test in §3 is a construction
  check, not a market observation.
* **`NOT_TESTED` — seasons other than 2021 Q4.** The ten days are the first ten
  of the validation block by file order (M5 §context), all from one quarter.
* **`NOT_TESTED` — a quote above 600 that the market actually pays.** Reachable
  only on a day whose bus prices exceed `ask + wear`; none is in the ten.

## 8. Commit and hashes

* Live formal manifest: `V7_candidate_009`, `config_sha256`
  `07ab27f726fc7995ac5aeeff11dbaa8a3211d48e43248f904fc75215f5be8150`
  (`07ab27f7`), code manifest revision `287b25e`, 33/33 pinned sources matching.
  Nothing in that set was edited, so no re-freeze is implied.
* Delivery commit: the three new files plus this report, on
  `audit-remediation-2026-11-15`.

## 9. What this means for M5-B

1. The band is no longer a reason any v8 action is unreachable; the remaining
   reason is the market's own price level, already measured in M3 (+13.76 to
   +45.69 CNY/day from a raise inside the old band) and reproduced here as the
   fleet moving from −2033 to −1490 by withdrawing one unit.
2. Building the v8 environment is therefore a *protocol* task, not a price
   task: the band constant exists, the window builder exists, and what remains
   is a new manifest whose env declares it.
3. Before that, the CEM/CMA-ES offline comparison of M7 §8 is still the cheaper
   question to answer: whether any quote vector in `[0, 1500]` earns more than
   the truthful arm on a validation day, given that the tail's own prices stop
   near 600.
