# Per-period day certificate: full 136-day library

Date: 2026-12-04. Status: **complete**. Every library day is measured with the
training reward path's own certificate, at the truthful quote, over all 96
periods at the gateway and the four storage buses (480 probes per day). No day
is `INCOMPLETE`. The candidate is still **not finalised** and the pretraining
validation record is **not** written; this report is the measurement the
protocol decision asked for before changing the budget.

Evidence:

- `reports/v8/qualification_certified/library_*.json` — one file per day.
- `reports/v8/qualification_certified/progress.json` — 11 batch records; the
  driver's final verification reports `dates_required: 136`,
  `dates_recorded: 136`, `dates_unique: true`, `certification_versions:
  ["per_period_v1"]`, `probe_counts: [480]`, `complete: true`.
- `reports/v8/qualification_summary.json` — the statistics below.

## Coverage

| Check | Result |
| --- | --- |
| Days required / measured | 136 / 136 |
| Unique dates | true |
| Certification version | `per_period_v1` only |
| Probes per day | 480 |
| `INCOMPLETE` days | 0 |
| Days that failed to clear at the truthful quote | 0 |

## Qualification rates

| Split | Days | Qualified | Unqualified | Rate |
| --- | --- | --- | --- | --- |
| train | 90 | 80 | 10 | 0.889 |
| validation | 18 | 13 | 5 | 0.722 |
| test | 18 | 14 | 4 | 0.778 |
| holiday | 10 | 9 | 1 | 0.900 |
| **all** | **136** | **116** | **20** | **0.853** |

Monthly (measured / qualified): 2021-06 7/7, 2021-07 8/7, 2021-08 7/6,
2021-09 8/7, 2021-10 16/16, 2021-11 8/6, 2021-12 16/11, 2022-06 7/6,
2022-07 7/6, 2022-08 7/6, 2022-09 8/8, 2022-10 15/13, 2022-11 7/6,
2022-12 15/11. No MAM (spring) day exists in the library, so no spring rate
is claimed.

Season (unqualified / measured): DJF 9/31, SON 6/62, JJA 5/43, MAM 0/0. The
winter cluster (2021-12 and 2022-12) is the largest; it is a property of the
library's coverage, not a finding about seasons.

## Why a day is unqualified

20 days; a day can fail more than one check, so the counts sum higher.

| Reason | Days |
| --- | --- |
| `NONSMOOTH_OR_FAILED` (price neither smooth nor bracketed at some period) | 16 |
| `PHYSICAL_AUDIT_FAILED` (relaxed physical audit) | 6 |
| exact physical audit failed | 0 |
| AC replay failed | 0 |
| clearing failure | 0 |

Days whose price certificate passes but that are still not settlement-eligible
(the price certificate never replaces the physical audit):

- `2021-12-05` (train), `2021-12-08` (validation), `2021-12-25` (validation),
  `2022-10-02` (holiday).

`2022-11-04` and `2022-12-02` (train) fail both the price and the physical
audit. Every remaining unqualified day fails only the price certificate.

## The Branch A hole, measured

The retired acceptance artifact measured one period per day (the peak) and
admitted 122 of 136 days. The per-period certificate admits 116. The
difference is not one-directional:

- **9 days the old probe admitted, the certificate rejects** — `2021-08-07`,
  `2021-09-18`, `2021-11-16`, `2022-06-03` (train), `2021-12-04`,
  `2021-12-21` (validation), `2022-10-07`, `2022-12-30`, `2022-12-31` (test).
  All nine are `NONSMOOTH_OR_FAILED` at a non-peak period.
- **3 days the old probe rejected, the certificate admits** — `2021-07-26`,
  `2021-08-14` (train), `2022-06-05` (train).

So the old artifact was a poor classifier in both directions, and 4 training
days that were "qualified" under it are not qualified now.

## Training-block budget under the fixed calendar

Rule (`reports/v8/execution_accounting_policy.md`): fixed 90-day calendar, no
day substitution, an unqualified day produces no effective step, and rounds
are added until the effective floor is met.

| Quantity | Value |
| --- | --- |
| Qualified training days | 80 of 90 |
| Effective block steps per round (worst case, each bad day loses all 24) | 80 × 24 = 1920 |
| Nominal block steps per round | 90 × 24 = 2160 |
| Effective floor | 21600 |
| Rounds needed | ceil(21600 / 1920) = **12** |
| Effective steps at 12 rounds | 23040 (margin 1440) |
| Existing protocol ceiling | 15 rounds |
| Effective steps at 15 rounds | 28800 |

The existing episode budget (10–15 rounds) is therefore too low at its floor:
10 rounds yield at most 19200 effective steps, below 21600. On 2026-12-04 the
user set the budget at **12–15 rounds**; it is re-frozen in `V8_candidate_008`
(`fb77ed15`) with `episodes_per_seed` 1080–1350 and nominal block steps
25920–32400 (`reports/audit_remediation_2026-11-15/REFREEZE_V8_005.md`).

## Consequences that are not blockers

- Validation: 5 of 18 days abort at the truthful quote. The frozen best-round
  rule carries every aborted validation day at that round's worst cleared
  delta, so the validation metric is defined, but it is computed over 13
  directly cleared days.
- Test and holiday: 4 of 18 and 1 of 10 days are unqualified. They never enter
  training or model selection; an evaluation that clears them will have to
  report the failed days rather than substitute a price.
- The certificate bounds the day at the truthful quote. A training window
  clears from its own carried SOC under the policy's quotes, so the
  window-level abort count is not claimed equal to the day-level count; the
  budget above is a lower bound on loss, and the 12–15 round span is what
  absorbs the difference.

## NOT_TESTED

- The number of blocks a training-window abort actually loses. The certificate
  records the day verdict, not the failing block index.
- Whether the policy's quotes make qualified days abort. Only the first formal
  seed measures that; the effective step counter and the audit report it.
- A nonsmooth or unbracketed region *between* probe points. 480 probes per day
  is a grid, so the certificate is a screen at those points, not a continuity
  proof over the day.

No formal training is authorised by this report.
