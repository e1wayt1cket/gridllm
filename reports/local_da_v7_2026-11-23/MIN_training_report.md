# Minimal v7 run: 60 episodes, seed 71

A non-formal run (`formal_launch: false`) on the frozen v7 sources under
`1cc6cb49`. It is not a KPI result: it covers 20 training days and 8
validation days, and the last of its three validation rounds did not complete.

Command:

```
PYTHONPATH=src python src/train_local_da_v7.py --seed 71 --exposures 3 \
  --min-rounds 3 --max-rounds 3 --max-episodes 60 --early-stop-patience 1 \
  --run-id MIN_local_da_v7_c006_seed71b --train-days 20 --validation-days 8 \
  --seconds 300
```

Run directory `runs/MIN_local_da_v7_c006_seed71b/`. Training finished all 60
episodes at 14:27; the process was stopped for system memory pressure while
round 3 was being validated, so `run_manifest.json` carries `stopped: null`
and no final checkpoint exists. Rounds 1 and 2 are complete:
`eval_history.json`, `checkpoints/step_00000480`, `checkpoints/step_00000960`,
and the `best/` bundle.

## Learning signal

Updates start only after `start_steps = 480`, so the first round is pure
collection.

| Episodes | Actor updates (end) | Mean `delta_fleet` over the decade |
| --- | --- | --- |
| 1–10 | 0 | -1.27 |
| 11–20 | 0 | -0.08 |
| 21–30 | 240 | -2.00 |
| 31–40 | 480 | -4.11 |
| 41–50 | 720 | -6.79 |
| 51–60 | 960 | -6.95 |

The training row's `delta_fleet` is the sum of that episode's per-block reward
terms, not a settlement payoff. It moves away from the truthful baseline over
the update window.

## Validation

Eight validation days, deterministic policy, `--seconds 300`.

| Round | Episode | Updates | Aborted days | Mean fleet delta (CNY/day) | Median | Days > 0 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20 | 0 | 1 | -57.45 | -31.40 | 2/8 |
| 2 | 40 | 480 | 0 | -2415.05 | -2428.42 | 0/8 |

Round 2 is not one bad day: every day lands between -1796 and -3163, and every
unit averages between -466 and -672. After 480 updates the policy is
consistently worse than truthful by an order of magnitude, not occasionally.

The `best/` bundle holds round 2, because the selection key compares aborted
days before the mean (`selection_key`): round 1 carries one aborted day and
round 2 none, so a round that loses forty times as much is selected. That is
the approved precedence working as specified; the run shows what it costs when
an abort is rare but the payoff gap is large.

`gap_solved_blocks` was 165 of 192 (round 1) and 177 of 192 (round 2): most
blocks were accepted on the declared gap bound rather than a certificate.
`price_retried_blocks` was 2 (round 1) and 0 (round 2).

## The aborted day, diagnosed

Round 1 aborted `2021-11-12` at block 18 with `PRICE_SOLVE_FAILED`, after
`price_retried_blocks` had already counted one earlier retry in that day.
Replayed from the round-1 actors (`tmp/diag_block18.py`):

| Item | Value |
| --- | --- |
| Exact dispatch | optimal, gap 0.0 |
| Pricing solve | status 13, `price_retried: true` |
| Pricing objective | 4724.473227657509 |
| Pricing objective bound | 4724.47250886937 |
| Relative gap | 1.5e-7 |
| Pricing objective vs award | +6.7e-4 CNY, 1.4e-7 relative |
| LMPs extracted | yes |

So the retry at `BarQCPConvTol = 1e-7` can itself stop at status 13, with the
award's own prices and a 1.5e-7 relative gap, and the env still refuses the
block because it requires `Status == OPTIMAL`. The retry is necessary and not
sufficient. `clear_window` also has an objective-drift test that would have
passed here (6.7e-4 CNY against a 0.01 CNY tolerance); the refusal comes from
the status alone.

A fix is a protocol decision, not a tolerance bump: either accept a pricing
solve whose self-reported gap is inside a declared bound (the way
`gap_tolerance` already treats the exact model), or declare that this day may
abort. Until then the cost is bounded: an aborted day is unscored, its episode
leaves the replay buffer untouched, and the abort count enters the selection
key.

## What the policy converged to

Replayed from the round-2 actors (`best/`, step 960) on 2021-10-18, in
evaluation mode. A gate that is closed bids the truthful quote, so every leg
below is a gate the actor opened and then quoted.

| Unit | Legs open | Charge price | Charge quantity | Discharge price | Discharge quantity | Payoff delta |
| --- | --- | --- | --- | --- | --- | --- |
| ESS9 | 48/48 | 56–64 | 0.0000–0.0003 | 186–200 | 0.0000–0.0001 | -845.0 |
| ESS14 | 48/48 | 34–49 | 0.0000 | 98–118 | 0.0000–0.0001 | -861.8 |
| ESS17 | 48/48 | 150.0 | 0.4000 | 300.0 | 0.4000 | +17.5 |
| ESS27 | 48/48 | 35–44 | 0.0000 | 49–73 | 0.0000 | -747.6 |

Three units declare a price and zero quantity in every one of the 24 blocks:
they offer nothing and trade nothing (charge and discharge 0.000 MWh over the
day, payoff -0.06, -0.04 and -0.02 CNY). The counterfactual they are scored
against is worth +844.9, +861.8 and +747.5 CNY, and it is state-dependent by
construction: the baseline arm re-clears each window with truthful quotes from
the SOC the policy left, and a policy that never trades holds SOC at 0.5, the
state where a flexible unit is worth the most. The truthful strategy does not
earn that counterfactual either — clearing the day with truthful quotes and
letting the SOC follow its own dispatch pays -45.6, -50.2, -43.4 and -42.6 CNY
on the same day — but its measured delta is exactly zero, block by block.
ESS17 quotes its whole box: both prices and both quantities at their upper
bounds.

Isolating the lever on the same day (`tmp/diag_withhold.py`, one day clear per
arm):

| Arm | ESS9 | ESS14 | ESS17 | ESS27 |
| --- | --- | --- | --- | --- |
| Learned quotes | -845.0 | -861.8 | +17.5 | -747.6 |
| Prices learned, quantities restored to 0.4 | +2.9 | +4.7 | -280.4 | +1.3 |
| Quantities learned, prices set to 0 | -844.4 | -854.4 | -4.7 | -746.1 |

Restoring the quantity recovers the whole loss on the three abstaining units;
zeroing the price changes nothing while the quantity is zero. The collapse is
the quantity leg alone. The fourth column also shows ESS17's corner prices are
harmful at full quantity (-280.4), so its +17.5 comes from the other three
units standing aside, not from a good quote of its own.

## Why the actor moved there

Round 2's critics were probed on three validation days, at the states the
converged policy visits, under three joint actions (`tmp/diag_critic_days.py`;
72 blocks). Q is in reward units, i.e. the payoff difference divided by
`fixed_scale = 100`.

| Unit | Q learned | Q truthful | Q restored minus Q learned | True per-block advantage of trading |
| --- | --- | --- | --- | --- |
| ESS9 | -0.638 | -0.434 | -0.007 | +0.352 |
| ESS14 | -1.463 | -1.275 | -0.032 | +0.359 |
| ESS17 | +0.501 | +0.831 | +0.009 | — |
| ESS27 | -1.998 | -2.421 | -0.043 | +0.311 |

The critics value the switch from zero to rated quantity at 0.007–0.043 reward
units per block, of the wrong sign, where the realised difference is
0.31–0.36. Three of the four critics also rank the converged quote slightly
below truthful, by 0.19–0.33, while its realised cost is about 8.5 reward
units per day. A critic that is nearly flat over the payoff's largest lever
gives the actor no gradient that preserves the quantity, and the small
residuals it does have do not agree in sign across units; the drift to the
corner is consistent with the actor following that near-noise gradient.

Round 1 shows the same drift starting earlier and crossing the other way: no
updates had run, the gates were still near a coin flip, and the legs that did
open bid charge prices of 71–77 and discharge prices of 49–154 at quantities
of 0.19–0.4 — already away from truthful, at a level that hurt on some days
and helped on others (day deltas from -325 to +94).

This is measured at one checkpoint. It does not establish whether more updates
make the critic resolve the lever, whether 128-sample batches over 960 updates
are simply too few, or whether the exploration that fills the buffer (uniform
redraws during a calibration episode, epsilon draws on open legs) leaves the
critic enough coverage of the trades that matter on these days.

## Is there a gain to be had at all

Two measurements say the room above the truthful quote is real but small.

A fixed quote pair — charge at or below 50, discharge at or above 150, full
quantity on both legs, the same four numbers every block — beats the truthful
counterfactual on all three tested days:

| Quote (charge, discharge) | 2021-10-18 | 2021-12-07 | 2021-12-04 |
| --- | --- | --- | --- |
| 50 / 150 | +37.7 | +126.0 | +97.7 |
| 100 / 250 | +177.9 | +236.1 | -379.1 |
| 150 / 300 | -271.7 | -3451.9 | -588.4 |

Fleet delta in CNY per day; the truthful quote is 0 on every day by
construction. A constant cannot be robust: the mid pair gains most on two days
and loses most on the third, so day-adaptation is what would be worth learning.

The ceiling, from a price-taking self-schedule at the day's own bus prices,
with the same wear, efficiency and terminal neutrality the market uses, and
with no network or clearing in the way: +84 to +197 CNY per unit per day
against truthful-day payoffs of -74 to +150. The bound ignores the unit's own
price impact — four 0.4 MW units on a 3.7 MW network is not a small share — so
the achievable part is below it.

In reward units, the whole available gain is 0.1–1.3 per day, about
0.004–0.013 per block, per unit. The do-nothing point costs about 8.5 per day,
0.35 per block. The critics measured above resolve neither: their error at the
converged state is 0.03–0.35 per block, larger than the entire headroom and of
the same order as the cliff they fail to see. That is the operative finding —
the learner is not failing to find a scarce edge, it is failing to see a
ten-unit drop.

## Not tested

- Round 3 never ran, so the run says nothing about whether the collapse
  continues.
- Nothing here is evidence about the formal 90-day schedule, the research KPIs
  (`pi_ai`, `delta_pi`) or a different seed.
- The cause is diagnosed at the level of one critic checkpoint on three days.
  No arm of this run trains with more updates, a larger batch, a different
  reward scale, or a critic with the quantity lever emphasised, so none of the
  candidate explanations is separated from the others.
- The single-day arm comparison re-clears the market with a modified action,
  so it is a counterfactual on one day, not a re-trained policy.
