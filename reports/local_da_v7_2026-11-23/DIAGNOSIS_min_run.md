# Why the minimal run's policy collapsed

Scope: `runs/MIN_local_da_v7_c006_seed71b/`, protocol v7 `1cc6cb49`, seed 71,
60 episodes of which the first 40 are captured in the `best/` checkpoint
(step 960, episode 40). Everything below is a replay of that checkpoint: the
same weights, the same days, the same clearing. Numbers are fleet sums in CNY
per day unless stated.

## What is being explained

| Observation | Value |
| --- | --- |
| Validation mean fleet delta, round 2 (8 days) | -2415.05 |
| Validation round 1 (no updates), same days | -57.45 |
| Training log at episode 39, its own day (2021-08-14) | -5.48 reward units (-548 CNY) |
| The same checkpoint, deterministic, on 2021-08-14 | -1107.5 CNY |
| The same checkpoint, deterministic, on 2021-07-28 | -1643.6 CNY |
| The same checkpoint, deterministic, on 2021-10-18 | -2436.8 CNY |

The training log and the validation differ by a factor of two to four on the
same days with the same weights. That gap is the first finding, not a
measurement artefact to be explained away.

## 1. The market, the settlement and the price legs are not the cause

`PASS`. The isolation arm on 2021-10-18 re-clears the day with the learned
prices and the quantities restored to rated power: -845.0, -861.8 and -747.6
become +2.9, +4.7 and +1.3. Setting the prices to zero while the quantity
stays at zero changes nothing (-844.4, -854.4, -746.1). The loss is one lever:
the quantity leg. The settlement ledger, the pricing solve and the counterfactual
all price that leg consistently; the ledger's closure residual is an identity.

The pricing-certificate abort (1 of 16 evaluated validation days) is a separate
defect with its own record: the retry itself returned Gurobi status 13 with a
1.5e-7 self-reported gap and the award's prices, and `clear_window` refuses on
the status alone.

## 2. The reward has the right sign and a size that is a rounding error

`PASS` (measured), `INFERRED` (consequence). From the saved buffer, 960
transitions:

| Item | Value |
| --- | --- |
| Reward mean / std | -0.0195 / 0.2125 |
| Reward range | -1.189 to +1.082 |
| Mean reward, open legs, quantity > 0.35 | -0.0126 to -0.0195 |
| Mean reward, open legs, quantity < 0.05 | -0.0444 to -0.0890 |

More quantity earns more: the gradient has the right sign and is 0.03–0.07 per
block. The whole available gain measured separately is 0.004–0.013 per block.
`fixed_scale = 100` was introduced when the old engine's payoffs were in the
thousands; in this market a unit's daily cash flow is O(100) CNY, so the
decision that matters is a 0.01–0.05 difference on a signal whose noise the
critic has not yet driven below 0.03.

## 3. Exploration hides the policy that is deployed

`PASS`. Same checkpoint, same days, three action rules:

| Day | Hard gate (deployed) | Gate sampled, no epsilon | Full training arm |
| --- | --- | --- | --- |
| 2021-10-18 | -2436.8 | -1981.0 | -1239.3 |
| 2021-07-28 | -1643.6 | — | -827.5 |
| 2021-08-14 | -1107.5 | — | -742.5 |

The deployed rule loses two to three times what the training rule loses on the
same day. The mechanism is not noise: the reward is a comparison against a
counterfactual cleared from the state the policy left, and a single exploratory
trade moves that state, which lowers the reference value for every following
block. The exploration therefore does not merely add variance to the reward; it
restores the reference the policy is judged against.

The buffer reflects this. In the last stored episode that is not a calibration
episode, the open-leg charge quantity is 0.035–0.08 and 25–54% of legs are
closed (a closed gate bids the truthful quote, which trades). There is no
episode in which a unit is idle because the policy chose to be idle for a whole
day, so neither the critic nor the actor ever values the state the deterministic
policy enters.

## 4. The critic cannot rank the decision at this checkpoint

`PASS` (measured at step 960), `INFERRED` (why). On three validation days, at
the states the deployed policy visits:

| Unit | Q(learned) | Q(truthful) | Q(full quantity) - Q(learned) | True advantage of full quantity |
| --- | --- | --- | --- | --- |
| ESS9 | -0.638 | -0.434 | -0.007 | +0.352 |
| ESS14 | -1.463 | -1.275 | -0.032 | +0.359 |
| ESS17 | +0.501 | +0.831 | +0.009 | — |
| ESS27 | -1.998 | -2.421 | -0.043 | +0.311 |

The critic's error on the largest lever in the environment is several times the
map from action to payoff it is supposed to learn, and its sign is wrong on
three units. Contributions, in order of evidence:

- **Under-training**: 480 updates over 960 transitions, batch 128. The frozen
  formal budget is 21,600–32,400 block steps and 21,120–31,920 updates; this
  checkpoint is at 2.3% of that.
- **The bootstrap target is deterministic while the data are exploratory**:
  `_target_quotes` uses the hard-gated target policy, so the critic is asked to
  value next actions it never saw executed, in states its data never reached.
- **The clearing response is discontinuous in the quote**: a market schedules
  the unit, so payoff as a function of the declared quantity is a step, not a
  slope, and the critic has 960 samples to find the step.

## 5. No anchor: the actor drifts to the no-quantity corner

`PASS` (arms C against A of `EXPERIMENTS_knobs.md`).

The v7 actor loss is the W7 hinge:
`loss = -relu(advantage - delta_eff).mean()`, with
`advantage = Q(policy quote) - Q(truthful quote)` and
`delta_eff = max(hinge_twin_gap_weight * |Q1 - Q2|, advantage_hinge_delta)`,
`advantage_hinge_delta = 0.10` and `hinge_twin_gap_weight = 1.0`. Nothing in it
holds the quote near truthful except the anchor, and the anchor is off:
`anchor_weight = 0.0` because the calibration rejected every positive weight.

Two arms separate the anchor from the hinge. With `anchor_weight = 0.01`, the
smallest positive value on the calibration grid, all four units keep 0.40 MW on
both legs in every block and the round-2 validation improves by a factor of 5.8
(-2415.0 to -417.4), three units positive. With the anchor off and
`advantage_hinge_delta` lowered to 0.02 the trajectory is unchanged to within
5 CNY — and structurally so, because the mean twin gap at these updates is
0.106–0.163, above both constants, so the binding floor never moved.

An earlier reading of this document treated the hinge's silence as the cause.
It is a symptom. Measured inside training, the hinge fires on 19–43% of every
batch and the actor loss is non-zero in every update (Table in
`EXPERIMENTS_knobs.md` §4); the silence appears only at the states the
*collapsed* policy visits, where every quote is nearly as bad as truthful. What
drifts the policy there is the untrained critic's noise with no anchor to
resist it (`INFERRED`); what keeps it there is that the anchor is absent in
every later update too.

One unit escapes even the anchored arm: ESS17 quotes both prices and both
quantities at the box ceiling in every block of every arm, including the
untrained round 1, and carries the whole remaining loss (-534 of -417). That is
a separate, corner-saturation failure and is measured in
`EXPERIMENTS_knobs.md` §6.

## 6. The gate dilutes the quantity leg's gradient

`PASS`. A quote is executed only when its gate is sampled open; otherwise the
unit bids the truthful quote. At the checkpoint the measured open probability is
0.5–0.88 by unit, and the straight-through surrogate carries the factor
`p(1-p)`. The actor's own quantity is therefore executed in roughly half to
three quarters of blocks, and the rest of the day it is trading truthfully, so
the loss its quote causes is diluted at the point where the gradient is taken.

## 7. Selection and budget

`PASS`. The abort-first key (`aborted_days` ascending, then the mean) selected
round 2 over round 1 because round 1 carries one aborted day: the selected
policy is the one that loses forty times as much. That is the approved
precedence applied correctly, and it is the wrong outcome whenever the payoff
gap is larger than the abort-day noise. The run also never completed round 3,
so no selection decision was revisited.

## Ranked causal chain

`INFERRED` from the measurements above, in the order each link was measured:

1. The critic starts from initialization at block 481 and is trained on 960
   transitions; it cannot resolve the action-to-payoff map (§4). `INFERRED`.
2. With no anchor the actor follows the critic's noise and the quantity leg
   falls within ~100 updates. `PASS`: the anchored arm holds 0.40 on every
   block, the unanchored one does not (`EXPERIMENTS_knobs.md` §2).
3. Because the gate is sampled and epsilon redraws 5–20% of open legs, the unit
   keeps trading in a minority of blocks, and every such block pulls the
   state-dependent counterfactual back down (§3). The training reward therefore
   stays near -0.05 per block while the deployed policy loses -0.25. `PASS`.
4. That mixture is also what the critic is trained on, so the states the
   deployed policy enters (an idle day at SOC 0.5, the richest counterfactual)
   are absent from the data, and the critic never assigns them their cost.
   `PASS` (buffer composition), `INFERRED` (the consequence).
5. Validation is the first deterministic measurement; it shows the collapse.
   The selection key then prefers the collapsed round for lacking an abort.
   `PASS`.
6. At the collapsed states the hinge's advantage falls below its floor in
   96–100% of blocks. This is a consequence of step 2, not a cause: during
   training the hinge fires on 19–43% of every batch, and lowering its constant
   floor changes nothing because the twin gap binds first
   (`EXPERIMENTS_knobs.md` §3–§4).

Steps 1, 3, 4 and 5 are measured; the chain's composition is still an
inference. Step 2 is the one the arms turned from hypothesis into measurement.
The remaining loss in the anchored arm is one corner-saturated unit, not the
fleet.

## What would settle each open question

| Question | Minimal experiment | Discriminator | Outcome |
| --- | --- | --- | --- |
| Is under-training the cause of the critic's error? | More updates and a larger batch on the same 20 days, no other change | `Q(full quantity) - Q(zero quantity)` approaches +0.35 per block | not run |
| Is the hinge's floor the stop on learning? | Log the hinge's advantage and firing rate per update, and lower the floor | the firing rate leaves 0% and the quantity leg recovers | firing is 19–43% and already non-zero; lowering the constant changes nothing (`EXPERIMENTS_knobs.md` §3–§4) |
| Does the exploration mask or cause the drift? | Score every episode with the deterministic policy as well as the training arm | the training log starts tracking the validation | not run |
| Is the missing anchor the cause of the drift? | One arm with `anchor_weight > 0` | the quantity leg stays above 0.2 | `PASS`: 0.40 on every block, validation 5.8× better (`EXPERIMENTS_knobs.md` §2) |
| Is the state-dependent counterfactual itself the problem? | Score the deployed policy against the truthful strategy's own day payoff as a second column | the two columns agree on the collapse | not run |
| Is the budget the binding constraint? | Run past the schedule the recorded run reached | the trend across validation rounds | at 60 episodes the collapse is flat, not recovering (`EXPERIMENTS_knobs.md` §5) |
| Is the twin-gap floor harmless? | One arm with `hinge_twin_gap_weight` reduced | the quantity leg recovers without an anchor | not run |

## Not tested

- One seed, one checkpoint, three to five days per probe. No probe was repeated
  on a second checkpoint, so the trajectory of each quantity is a snapshot.
- The C2 shaping's share of the per-block reward was not separated from the
  differential. It telescopes over a full day by construction, so it cannot
  change a day total, but it can distort the per-block target the critic fits.
- Nothing here says the formal 90-day run would collapse the same way. Every
  statement above is about 40 episodes at 2.3% of the frozen update budget.
- The reward-scale mismatch (§2) is measured, but no arm ran with a different
  scale, so the claim that it costs learning is argued, not shown.
- Four knob arms were run after this document was first written. Their results
  and the corrections they forced are in `EXPERIMENTS_knobs.md`; §5 and the
  ranked chain above are the corrected reading.
