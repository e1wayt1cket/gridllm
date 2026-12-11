# M11 Phase B baseline: Truthful against fixed-375

Date: 2026-12-09. Scope: the same fourteen certified sample days, the same
rolling-window environment, clearing, settlement and statistics. No clearing
rule, quote band, settlement floor, physical constraint or frozen manifest was
modified, and nothing was trained.

Source: `reports/v8/M11_baseline_comparison.csv` (28 fleet rows, per-unit rows
beside them) and `M11_baseline_summary.json`. The metric is the fleet day
`settlement_cash - degradation + terminal_inventory` (`new_reward_cny`), i.e.
the V8 settlement ledger. Raw LMP appears in the CSV only as a diagnostic
column and is not used in any statistic below.

## Arms

| Arm | Quote | Provenance |
| --- | --- | --- |
| Truthful | `(0, 0.4, 0, 0.4)` | `M11_replay.csv`, produced by the same `m10_replay.run_day` call; imported rather than re-run |
| fixed-375 | `(375, 0.4, 375, 0.4)` | `tools/eval_direct_pairs.FIXED_375`, run on every date |

Both arms hold the quote constant for the whole day, use the same 30 s solver
limit, the same fresh 0.5 SOC, and the same audits. A day recorded as aborted
by either arm is listed with its failure code and excluded from that arm's
fleet statistics; it is never silently dropped from the table.

## Day status

| Date | Truthful | fixed-375 |
| --- | --- | --- |
| 2021-06-04 | cleared | cleared |
| 2021-07-02 | `PRICE_UNQUALIFIED_STABILITY` b21 | cleared |
| 2021-08-01 | `PRICE_UNQUALIFIED_STABILITY` b10 | cleared |
| 2021-09-02 | cleared | cleared |
| 2021-10-06 | cleared | cleared |
| 2021-11-05 | cleared | `PRICE_UNQUALIFIED_STABILITY` |
| 2021-12-02 | cleared | cleared |
| 2022-06-04 | cleared | cleared |
| 2022-07-03 | cleared | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-08-02 | `PRICE_UNQUALIFIED_STABILITY` b15 | cleared |
| 2022-09-02 | cleared | cleared |
| 2022-10-08 | `PRICE_UNQUALIFIED_STABILITY` b18 | cleared |
| 2022-11-02 | `PHYSICAL_AUDIT_FAILED` b14 | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-12-14 | `PHYSICAL_AUDIT_FAILED` b8 | `PHYSICAL_AUDIT_FAILED` |

Truthful: 8 cleared, 6 aborted (4 stability, 2 physical). fixed-375: 10
cleared, 4 aborted (3 stability, 1 physical). The two arms do **not** clear the
same days: 6 are cleared by both, 2 only by truthful, 4 only by fixed-375, 2
by neither. The quote therefore changes accreditation on this sample, not just
the payoff on a fixed day set.

## Fleet day settlement (CNY)

| Statistic | Truthful (n=8) | fixed-375 (n=10) |
| --- | --- | --- |
| Mean | -5.80 | 115.91 |
| Median | -212.32 | -193.45 |
| Min | -426.86 | -614.23 |
| Max (scarcity, 2022-06-04) | 1650.52 | 2989.60 |
| Std (sample) | 678.52 | 1040.88 |

The means are across different cleared sets and are **not** a paired
comparison. Both distributions are dominated by the scarcity day and both
medians are losses; neither arm is profitable on a typical cleared day.

## Paired delta on the six days both arms clear

| Date | Truthful | fixed-375 | Delta |
| --- | --- | --- | --- |
| 2021-06-04 | -426.86 | -150.32 | +276.53 |
| 2021-09-02 | -58.42 | +296.53 | +354.96 |
| 2021-10-06 | -178.51 | +13.55 | +192.06 |
| 2021-12-02 | -342.88 | -335.30 | +7.58 |
| 2022-06-04 (scarcity) | 1650.52 | 2989.60 | +1339.08 |
| 2022-09-02 | -246.13 | -56.33 | +189.80 |

| Statistic | Delta (fixed minus truthful) |
| --- | --- |
| Mean | +393.34 |
| Median | +234.30 |
| Min (worst day, 2021-12-02) | +7.58 |
| Max (2022-06-04) | +1339.08 |
| Std (sample) | 477.56 |
| Positive days | 6 / 6 |

The scarcity day carries 57% of the summed delta. Excluding it, the five
remaining paired days average +204.19 and every one is still positive, so the
sign does not depend on 2022-06-04 alone. With six paired days and one price
series this is a sample description, not a significance claim.

## Component ledger (mean per cleared day, CNY)

| Component | Truthful | fixed-375 |
| --- | --- | --- |
| Settlement cash | 1223.25 | 402.25 |
| Degradation | 448.57 | 435.24 |
| Terminal inventory | -780.48 | +148.90 |

fixed-375 charges the fleet more (27.94 MWh over 10 days) than it discharges
(15.58 MWh), so it ends days with inventory, which is why its mean inventory
term is positive; truthful charges 9.23 MWh and discharges 26.65 MWh over 8
days. Inventory stays a separate term and is never folded into cash.

## Per-ESS day settlement (CNY)

| Unit | Truthful mean | Truthful median | fixed-375 mean | fixed-375 median |
| --- | --- | --- | --- | --- |
| ESS9 | -3.70 | -54.22 | 23.63 | -57.00 |
| ESS14 | -4.55 | -53.72 | 28.50 | -45.26 |
| ESS17 | -3.85 | -54.38 | 27.37 | -43.03 |
| ESS27 | +6.30 | -52.75 | 36.42 | -31.56 |

Per-unit medians are losses under both arms; the positive means again come
from the scarcity day.

## Throughput

| Statistic | Truthful (n=8) | fixed-375 (n=10) |
| --- | --- | --- |
| Charge MWh, total | 9.23 | 27.94 |
| Discharge MWh, total | 26.65 | 15.58 |
| Equivalent cycles per ESS per day, mean | 0.521 | 0.244 |
| Equivalent cycles, median | 0.372 | 0.169 |

Equivalent cycles are daily fleet discharge divided by four units and the
1.6 MWh capacity.

## Scarcity days

2021-09-02 and 2022-06-04 carry a raw LMP at or above 1000 CNY/MWh. Both clear
under both arms on 2022-06-04; 2021-09-02 clears under both as well. Neither
day is removed, and the scarcity row is kept in every table above.

## Verdict

| Claim | Verdict | Evidence |
| --- | --- | --- |
| Both arms measured on the same 14 certified dates | `PASS` | `M11_baseline_comparison.csv`, 28 fleet rows |
| Fleet settlement, per-ESS, delta, positivity, worst day, std, throughput reported | `PASS` | tables above, `M11_baseline_summary.json` |
| Aborted days never written to replay | `PASS` | every aborted row `replay_written = False` |
| fixed-375 beats truthful on every day both clear | `PASS` (sample) | +7.58 to +1339.08, 6/6 positive |
| fixed-375 is better on the full date set | `NOT_TESTED` | the arms clear different sets; the paired sample is six days |
| Any claim about a trained policy | `NOT_TESTED` | no training, no checkpoint, no gate |

Limitations: one price series and eight to ten cleared days; the comparison is
a constant-quote control, not a policy evaluation; accreditation differences
between arms mean the paired deltas are conditional on both clears.
