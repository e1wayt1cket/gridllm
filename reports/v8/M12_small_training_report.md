# M12 small-scale settlement_v1 trial

Date: 2026-12-10. Scope: a short MATD3 trial under the V8 settlement ledger
(`settlement_v1`) to check that the training pipeline, reward alignment,
physical audit and preliminary validation behave correctly. This is not a
formal launch. No candidate was finalised, and no clearing rule, quote band,
settlement floor, secondary limit, certification threshold or physical
constraint was changed. Training used a new run id, a fresh actor and critic,
a new replay buffer, and none of the seed 11 replay or critic.

Sources: `runs/M12_trial_seed101b/` (`run_manifest.json`, `episodes.csv`,
`eval_history.json`, `train.log`, `tensorboard/`), `reports/v8/M12_training_metrics.csv`,
`reports/v8/M12_validation_comparison.csv`, `reports/v8/M12_validation_summary.json`.
The earlier partial run `runs/M12_trial_seed101` was stopped by the environment
with no checkpoint and is kept as evidence only; it contributes nothing here.

## Run identity

| Item | Value |
| --- | --- |
| Run id | `M12_trial_seed101b` |
| Protocol / config | `local_da_direct_v8`, config `12ebb7bc68ac…` |
| Code revision | `b452115` |
| Seed | 101 |
| Reward version | `settlement_v1` |
| Selection metric | `fleet_day_settlement_cny` |
| Train days | 10 (first certified days of the training split) |
| Validation days | 18 (full validation block) |
| Rounds / episodes | 2 / 20 |
| Started / stopped | 2026-12-09T20:37:07 / 2026-12-09T22:46:26 |
| Elapsed | 7759 s (2.16 h) |
| Formal launch | `false` |

## Pre-training checks

| Check | Result | Evidence |
| --- | --- | --- |
| `reward_version` is `settlement_v1` | `PASS` | `run_manifest.json` field |
| New actor and critic from scratch | `PASS` | fresh run id; `resume.resumed: false` |
| New replay buffer instance | `PASS` | `resume.resumed: false`; buffer writes start at episode 1 |
| No old replay loaded | `PASS` | `resume.resumed: false`; no load call in run |
| No old critic loaded | `PASS` | same |
| Replay writes `env.block_settlement` only | `PASS` | `rl_da_direct.train_day` replaces collected payoff with `block_settlement`; identity below |
| Validation and best use `fleet_day_settlement_cny` | `PASS` | `run_manifest.json` `selection_metric`, `payoff_basis`; `eval_history.json` `metric` |
| Price certification, physical audit, AC replay enabled | `PASS` | no audit disabled; 5 training aborts and 11 checkpoint validation aborts come from these stages |
| Failed windows produce no normal reward and no replay write | `PASS` | aborted episodes have empty payoff columns and `buffer_writes = 0` |
| Code, config and data dates traceable | `PASS` | `code_revision`, `config_sha256`, `pair_id` per episode, `train_days`/`validation_days` in the manifest |

## Training record

| Quantity | Value |
| --- | --- |
| Nominal windows | 480 (20 episodes × 24) |
| Effective windows | 380 |
| Effective committed periods | 1520 (380 × 4) |
| Replay buffer writes | 360 (15 cleared days × 24) |
| Clearing aborts | 2 (`CLEAR_UNPROVEN`) |
| Price-certification aborts | 1 (`PRICE_UNQUALIFIED_STABILITY`) |
| Physical-audit aborts | 2 (`PHYSICAL_AUDIT_FAILED`) |
| AC-replay aborts | 0 |
| Gradient updates | 105, all in round 1; first update at episode 13 |
| Episode wall time | mean 148.9 s, median 144 s, min 40 s, max 497 s |
| Clearing time | mean 148.6 s, median 143.1 s |
| Update time (derived) | median 1.2 s; not separately instrumented |

Round 0 collected 240 transitions, below the batch size of 256, so no
gradient step ran until round 1. The episode wall time is almost entirely
clearing, certification and audits; 105 updates are a negligible share.

Per-round validation (full 18-day block):

| Round | Episode | Mean fleet settlement | Worst-case mean | Median | Aborted days |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 | -34.05 | -104.89 | -43.89 | 10 |
| 2 | 20 | +15.68 | -100.30 | -51.41 | 9 |

Best and final are the same checkpoint (round 2, `step_00000380`). The round
2 improvement in mean is not separable from the 105 updates and the change in
which days abort.

## Reward consistency

| Check | Result | Evidence |
| --- | --- | --- |
| Block reward equals the day ledger | `PASS` | `reward = settlement_cash - degradation + terminal_inventory`; max error 1.7e-13 over 15 cleared episodes |
| Raw LMP is not the reward | `PASS` | reward column derives from `day_settlement`; the raw-LMP counterfactual is a separate diagnostic column and is not used in reward, validation or selection |
| Degradation not double-deducted | `PASS` | identity above counts it once |
| Terminal inventory not double-counted | `PASS` | inventory enters once, on the day's last block; identity holds at day level |
| Failed windows not written | `PASS` | 5 aborted episodes: 0 buffer writes; total writes 360 = 15 × 24 |

## Policy behaviour

| Check | Value | Note |
| --- | --- | --- |
| Executed quotes outside the allowed band | 0 | `step` projects every action into the declared box before clearing and replay |
| Raw actor price quotes | [0.0, 411.39] CNY/MWh | inside [0, 1500] on every day and block |
| Raw actor quantity entries outside [0, 0.4] | 1726 over 18 days | all out-of-band entries are quantities; the projection clips them |
| Simultaneous charge and discharge | 0 periods | all arms, all days |
| SOC and power limits | no cleared window violated | 7 validation days aborted at `PHYSICAL_AUDIT_FAILED`, i.e. the audit refused them rather than passing them |
| Large unprofitable cycling | none observed | checkpoint mean 0.217 equivalent cycles per ESS per day, max 0.359 |
| Settlement-floor arbitrage | not exercised at scale | throughput stays low; charge/discharge legs do not form a repeated small-spread cycle |

The checkpoint is often inactive rather than trading: ESS9 and ESS27 settle at
exactly zero on 5 of 7 cleared days, and ESS17 is negative on all 7. The
positive mean over cleared days (+43.06) is carried by 2021-12-04 (+552.6,
which Truthful cannot clear) and 2021-12-25 (+271.4); the median over cleared
days is -42.89. Raw quantity projection to zero is the visible mechanism, but
this report does not separate projection from deliberate closure.

## Validation comparison

All three arms face the same 18 dates, the same fresh 0.5 SOC and the same
solver settings. Pair statistics use days both arms clear.

### Day status

| Date | Truthful | fixed-375 | checkpoint |
| --- | --- | --- | --- |
| 2021-10-18 | cleared | cleared | `PHYSICAL_AUDIT_FAILED` |
| 2021-11-12 | cleared | cleared | cleared |
| 2021-12-04 | `PHYSICAL_AUDIT_FAILED` | cleared | cleared |
| 2021-12-06 | cleared | cleared | cleared |
| 2021-12-07 | cleared | cleared | `PHYSICAL_AUDIT_FAILED` |
| 2021-12-08 | cleared | `PHYSICAL_AUDIT_FAILED` | `PHYSICAL_AUDIT_FAILED` |
| 2021-12-14 | cleared | `PHYSICAL_AUDIT_FAILED` | `PHYSICAL_AUDIT_FAILED` |
| 2021-12-21 | cleared | `PRICE_UNQUALIFIED_STABILITY` | `PRICE_UNQUALIFIED_STABILITY` |
| 2021-12-25 | cleared | `PHYSICAL_AUDIT_FAILED` | cleared |
| 2021-12-30 | `PRICE_UNQUALIFIED_STABILITY` | cleared | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-08-01 | `PRICE_UNQUALIFIED_STABILITY` | `PRICE_UNQUALIFIED_STABILITY` | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-08-02 | `PRICE_UNQUALIFIED_STABILITY` | cleared | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-08-05 | `PRICE_UNQUALIFIED_STABILITY` | cleared | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-08-12 | cleared | cleared | cleared |
| 2022-08-14 | cleared | cleared | cleared |
| 2022-08-17 | cleared | cleared | `PRICE_UNQUALIFIED_STABILITY` |
| 2022-08-28 | cleared | cleared | cleared |
| 2022-12-13 | cleared | cleared | `PHYSICAL_AUDIT_FAILED` |

Truthful: 13 cleared, fixed-375: 13 cleared, checkpoint: 7 cleared. The three
arms clear different subsets: 8 days differ between Truthful and fixed-375, 8
between Truthful and checkpoint, 8 between fixed-375 and checkpoint.

### Per-arm fleet day settlement (CNY)

| Statistic | Truthful (n=13) | fixed-375 (n=13) | checkpoint (n=7) |
| --- | --- | --- | --- |
| Mean | -205.89 | -363.78 | +43.06 |
| Median | -185.35 | -309.55 | -42.89 |
| Min | -560.31 | -1557.68 | -216.29 |
| Max | +482.51 | +42.48 | +552.57 |
| Std (sample) | 269.70 | 458.73 | 273.18 |
| Positive days | 1 | 3 | 2 |

These are not comparable means: the cleared sets differ. The checkpoint's
positive mean comes from 7 days, two of which dominate; its median is a loss.

### Paired deltas

| Pair | n | Mean | Median | Min (worst) | Max (best) | Std | Positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint minus Truthful | 6 | +74.06 | +117.34 | -211.15 (2021-12-25) | +235.80 (2021-12-06) | 165.68 | 4 / 6 |
| checkpoint minus fixed-375 | 6 | +298.78 | +425.34 | -222.55 (2021-12-06) | +821.43 (2022-08-28) | 409.56 | 4 / 6 |
| Truthful minus fixed-375 | 9 | +219.74 | +284.34 | -465.77 (2021-12-07) | +1447.69 (2022-12-13) | 657.29 | 5 / 9 |

The checkpoint is higher than Truthful on 4 of 6 paired days with a mean
+74.06, but n is 6, the standard deviation is larger than the mean, and the
checkpoint loses accreditation on 11 of 18 days. The fixed-375 advantage seen
on the training-block sample does not carry over to this validation block:
Truthful is higher by 219.74 on average, though the mean is dominated by
2022-12-13 and the median (+284.34) is not.

Scarcity contribution: no validation day carries a raw LMP at or above
1000 CNY/MWh, so there is no scarcity day in this block and the scarcity
contribution is zero by absence, not measured on a scarcity day.

## Verdicts

| Claim | Verdict | Evidence |
| --- | --- | --- |
| Training pipeline runs end to end with fresh weights and buffer | `TRAINING_PIPELINE_PASS` | 20 episodes, 2 rounds, 2 checkpoints, 18-day validation, `run_manifest.json` |
| Reward equals the settled day ledger and only cleared windows are written | `REWARD_ALIGNMENT_PASS` | identity ≤ 1.7e-13; 360 writes = 15 × 24; aborted writes 0 |
| Physical audit and price certification are enabled and enforce | `PHYSICAL_AUDIT_PASS` | 5 training aborts, 11 checkpoint aborts across these stages; no cleared window failed |
| Preliminary validation improvement | `INSUFFICIENT_TRAINING_EVIDENCE` | 105 updates over 20 episodes; paired n=6 with mean +74.06 and std 165.68; checkpoint clears 7/18 days |
| Formal improvement over fixed-375 | `NOT_TESTED` | this trial is not a formal evaluation and does not establish it |

## NOT_TESTED and limits

- One seed, 2 rounds, 105 gradient updates: no conclusion about a trained
  policy beyond "the pipeline executes". The checkpoint is barely past
  initialisation.
- The validation block has no scarcity day, so scarcity-day behaviour and
  scarcity contribution are `NOT_TESTED` here.
- The checkpoint's accreditation loss (11/18 days) is reported, not explained;
  separating projection-to-zero from deliberate closure needs a dedicated
  policy trace.
- One price series and 18 days; paired samples are 6 to 9 days. No
  significance claim is made.
- The 497 s episode is an outlier; its cause was not separated from clearing
  contention.
- No candidate was finalised; no formal training was launched or resumed.

Stop point: short trial and preliminary validation complete, awaiting human
review. Training is not extended automatically.
