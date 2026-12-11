# P1 real-market regression

Date: 2026-12-03. Purpose: on real market days, show that an unusable price
terminates the episode before a payoff or a replay write, and that a clean day
still clears and flushes its transitions. The per-case record is
`reports/v8/P1_regression_cases.csv` (JSON beside it).

Command:
`PYTHONPATH=src python tools/p1_real_market_regression.py --seconds 120`
(load date 2021-12-24; the episode cases drive the real
`DirectMATD3Trainer` and `LocalDABiddingEnvDirect`; the block cases call
`clear_window_v8` directly).

## Cases

| Case | Result | Evidence |
| --- | --- | --- |
| Normal day, truthful quotes | 24/24 blocks, counter 24, replay 24, qualification `SMOOTH_PASS`, bound 1105.2, max abs 304.3 | CSV row `normal_day` |
| Mixed episode: truthful blocks 0-21, recorded ep170 block-22 state | 22 blocks completed, abort `PRICE_UNQUALIFIED_MAGNITUDE`, counter 22, **replay 0**, lost 2 | CSV row `mixed_ep170_block_22` |
| ep170 block 22, recorded state | dispatch optimal, price `MAGNITUDE_FAILED`, bound 1200.2, max abs 1,095,403.2, no payoff, no replay | CSV row `ep170_block_22` |
| ep170 with ESS14 deviating (discharge 375) | `MAGNITUDE_FAILED`, bound 1200.2, max abs 1,204,051.7 | CSV row `ep170_ess14_deviating` |
| `DIRECTIONS_FAILED` | `NOT_TESTED` | Exact quote/SOC state is not in the run artifacts; the retry and standing-failure branches are covered by `tests/test_price_certification_v8.py` |
| Clearing infeasible (same window, load and reactive load x10) | `CLEAR_INFEASIBLE`, dispatch solver status 3, no price, no payoff | CSV row `clearing_infeasible` |

The ESS14 row matters because the recorded state leaves ESS14 at its truthful
quote; the anomaly is therefore not caused by one unit's deviation. The
deviating variant shows the guard is not keyed to the truthful quote either.

## Acceptance checks

| Criterion | Verdict | Evidence |
| --- | --- | --- |
| Normal day passes | `PASS` | 24 blocks cleared, 24 replay rows, certified `SMOOTH_PASS` |
| Anomalous price rejected | `PASS` | `PRICE_UNQUALIFIED_MAGNITUDE` on both ep170 cases |
| Termination before payoff | `PASS` | the failing block's `env.step` raises `EpisodeClearingError`; `payoff_computed` is true only for the 22 earlier blocks |
| Termination before replay | `PASS` | measured buffer length 0 after the aborted day; the trainer flushes a day only after all 24 blocks (`rl_da_direct.train_day`) |
| Certified re-solve used on success | `NOT_TESTED` | no `DIRECTIONS_FAILED` occurred in this matrix; the branch is unit-tested |
| Failure preserved, no zeroing | `PASS` | codes recorded verbatim; no leg or price substituted |
| No unqualified price in replay | `PASS` | replay 0 for the aborted day, so not even the cleared blocks entered |
| Abort statistics match lost block steps | `PASS` | 24 - 22 = 2 lost steps; the audit's `episodes * 24 - effective` uses the same counter |

## Measured accounting fact

On the aborted day the trainer's counter reached 22 while the replay buffer
stayed at 0. The counter advances by the completed blocks of a failed day
(`rl_da_direct.train_day` adds `len(pending)` on abort) so checkpoint
directories do not collide, but no transition from that day is trained on.
`audit_run`'s `block_steps_effective` reads that counter, so it measures solver
work, not buffered transitions. This belongs in the execution accounting
policy before the new candidate.

## NOT_TESTED and limits

- The exact `DIRECTIONS_FAILED` event is not reproduced (unrecoverable state).
- No case exercised a successful certified re-solve, because the retry only
  triggers on `DIRECTIONS_FAILED`.
- The infeasible case is a constructed load multiplier on one library day, not
  a recorded `CLEAR_INFEASIBLE` episode; the real 11 aborts in
  `FORMAL_1e8b9f3b_seed11` keep their recorded codes only.
- One real day and one fixed policy: this checks the guard, not policy
  behaviour across the library.

No criterion failed, so P1 does not block the new candidate.
