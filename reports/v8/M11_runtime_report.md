# M11 Phase C training-day runtime

Date: 2026-12-09. Scope: three certified days run through the direct
environment and trainer with a constant truthful quote and learning disabled.
The audits run as they do in training; none was disabled or relaxed. No
clearing rule, quote band, settlement floor, physical constraint or frozen
manifest was modified.

Source: `reports/v8/M11_training_runtime.csv` (3 day rows, 72 window rows).
`certification_s` covers the pricing re-solve and the probe certification;
`other_s` is the remainder (window construction, observations, probe block,
day settlement).

## Day totals (seconds)

| Date | Status | Total | Clearing | Certification | Physical audit | AC replay | Other | Committed periods | Buffer rows | Ledger error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021-06-04 | cleared | 67.46 | 6.67 | 47.83 | 0.014 | 0.089 | 12.86 | 96 | 24 | 1.4e-14 |
| 2022-06-04 | cleared | 141.57 | 19.50 | 95.38 | 0.033 | 0.171 | 26.48 | 96 | 24 | 1.7e-13 |
| 2021-12-02 | cleared | 135.68 | 14.41 | 94.93 | 0.032 | 0.153 | 26.15 | 96 | 24 | 8.5e-14 |

Certification is 67-71% of each day; clearing is 10-14%; the physical audit
and the AC replay together are below 0.2%. The three days are the normal day
and the two price-boundary days, so the range 67-142 s covers a quiet and a
stressed day.

## Per-window distribution (72 windows)

| Phase | Mean | Median | Min | Max |
| --- | --- | --- | --- | --- |
| Window total | 4.79 | 4.62 | 0.76 | 26.05 |
| Clearing | 0.56 | 0.52 | 0.05 | 2.83 |
| Certification | 3.31 | 3.64 | 0.50 | 8.19 |
| Physical audit | 0.001 | 0.001 | 0.001 | 0.003 |
| AC replay | 0.006 | 0.006 | 0.001 | 0.010 |
| Other | 0.91 | 0.20 | 0.10 | 21.32 |

The single 21-26 s window on each day is block 11, the probe block; its cost
lands in `other_s`, not in clearing or certification.

## Checks

| Check | Result |
| --- | --- |
| Effective windows per day | 24 / 24 on all three days |
| Effective committed periods | 96 / 96 on all three days |
| Replay buffer rows per cleared day | 24, one per block |
| Failed sample entering the buffer | 0: the day would abort before the flush |
| Block rows sum to the day ledger | max error 1.7e-13 over the three days |
| Abort of a day the replay cleared | 0: all three carry `replay_status = cleared` |
| Abort stage | none on these days |

The days were chosen as feasible certified days, and all three cleared, so no
aborted-day runtime is measured here. The failure path itself is unchanged:
an aborted window raises before the day settlement exists, so its committed
blocks never reach the buffer (the M11 replay and the Phase A tests cover
that path, not this timing run).

## Verdict

| Claim | Verdict | Evidence |
| --- | --- | --- |
| Day, clearing, certification, physical-audit and AC-replay time measured | `PASS` | tables above |
| Effective windows, committed periods and buffer rows reach the full day | `PASS` | 24 / 96 / 24 on all three days |
| No failed sample enters replay on these days | `PASS` | buffer equals cleared blocks; no abort occurred |
| Block settlement matches the day settlement | `PASS` | max error 1.7e-13 |
| No abnormal abort of a feasible day | `PASS` on three days; `NOT_TESTED` for other days |
| Cost of the full 90-day training block | `NOT_TESTED` | three days only; no gradient updates in this run |
| Validation-day runtime | `NOT_TESTED` | validation days were not timed here |

`INFERRED`: at the measured 67-142 s per training day, a 90-day block costs
roughly 1.7-3.5 h of clearing, certification and audits before gradient work.
The arithmetic is a lower bound, names the three measured days as its basis,
and is not a measurement of a training round.
