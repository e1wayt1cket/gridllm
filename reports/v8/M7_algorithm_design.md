# M7: V8 algorithm design (proposal)

Date: 2026-11-25. Scope: the learning-side changes V8 would need, proposed and
argued, **not implemented**. Nothing below is wired into the environment, the
trainer or the formal manifest, and no proposal here changes a frozen
interface; §10 lists the decisions that must be taken before any of them is
built.

The document's evidence base is the V7 record, not a new run: the collapse to
truthful and the zero-bounded delta (`docs/2026-11-25-truthful-headroom.md`),
the bid-cap sweep and its refusal switch
(`reports/market_mechanism_audit/M3_bid_cap_sensitivity.md`), the M2 mechanism
diagnosis, and the settlement measurements in `M4_model_fidelity.md`.

Verdict vocabulary as in `.claude/rules/reporting.md`. Design claims carry
`INFERRED` or `NOT_TESTED`; they are not results.

## 0. The problem the design must answer

Three measured facts constrain every proposal:

1. **The value signal is small and mostly level.** The truthful fleet's
   ten-day payoff at settlement prices is −2033 CNY in total, and the same arm
   at the clearing's own duals is −464 CNY: day-to-day variation is hundreds of
   CNY while the *difference* between two quote policies on the same day is tens
   (M3: +13.76 to +45.69 CNY/day of one unit's payoff). A critic trained on
   absolute payoffs spends its capacity on the day, not on the action.
2. **The action effect is not smooth.** The payoff as a function of a quote is a
   piecewise-linear image of a MILP; the M3 sweep shows a refusal switch where
   raising the ask from ~600 to 1500 changes the payoff from loss-making to
   exactly zero in one step.
3. **The policy collapsed to truthful.** The frozen arm's actor sits at the
   truthful vector, so the deviation regulariser earns nothing to trade off, and
   the measured delta is bounded at zero.

Any design that only enlarges the network or the learning rate does not touch
any of the three.

## 1. Paired critic

**Proposal.** Train the critic on the *difference* between two arms evaluated on
the same state: the selected action `a` and the truthful action `a*`. The critic
is a two-head network over a shared trunk,

```
f(s) = trunk(s)
Q(s, a)     = head(f(s), a)
Q*(s, a*)   = head(f(s), a*)      # a* is the constant truthful vector
D(s, a)     = Q(s, a) - Q*(s, a*)
```

with `a*` fixed at `da_quote_map_v8.TRUTHFUL`. Both heads are bootstrapped with
the same TD target applied to their own action, so `D` inherits the pairing's
variance reduction: the day's level cancels.

**Why it fits the evidence.** The settlement ledger already defines the
pairing this needs: `counterfactual_eval.settle_day` clears both arms over the
same day with the same terminal treatment, and `unit_cash` prices both at the
same bus. The training environment has no paired arm; the profit signal it
reports is the single-arm payoff. A pairing inside the critic is the cheapest
available substitute, since `a*` needs no extra clearing — it is the truthful
vector whose payoff the buffer already contains whenever exploration sampled
truthful.

**What would decide it.** On a fixed buffer, the empirical variance of `D`
against the variance of `Q`. If the pairing does not reduce it by a useful
factor, the added head is not paying for itself. `NOT_TESTED`.

## 2. Relative action-value difference estimation

**Proposal.** Make `D` the object the actor maximizes, and train it against the
*realized* difference. Two variants:

* **offline paired labels** — replay a fixed library of quote vectors on a
  small set of days through the M2-style window replica, record
  `Δpayoff = payoff(a) − payoff(a*)` per unit, and pre-train the critic's `D`
  head on them. This is supervised learning on data the environment cannot
  currently produce online.
* **online single-arm** — train `D` only through the TD recursion (as in §1),
  with the truthful payoff supplied by the buffer's exploration samples.

The first is honest but expensive: every label is a 24-window day clear. The
second is cheap and biased by the buffer's coverage of `a*`. The proposal is to
build the first as a bounded offline set (a few hundred labels) and use the
second online, reporting both losses separately.

**Why not just use absolute Q.** M4's ten-day table is the argument: the level
moves by 500 CNY across days and by tens within a day. A function approximator
that is good at the level is not thereby good at the difference, and the
difference is the research object (`pi_ai − pi_baseline`). `INFERRED`.

## 3. Uncertainty-aware advantage

**Proposal.** An ensemble of `E = 3` (odd) critics gives `D̄` and its spread
`σ_D` across members. The actor's ascent uses the lower confidence bound

```
A_LCB = D̄ − κ σ_D,     κ ≥ 0
```

with the update applied only where `A_LCB > 0`. Rationale: with the signal at
tens of CNY and the MIP's jumps, a single-critic advantage of +20 may be
indistinguishable from sampling noise; requiring agreement across ensemble
members makes a small advantage move the actor only when it is robust.

**Cost and risk.** Three critics triple the critic compute and the memory; the
v7 critic is centralized over all agents, so its input already grows with the
fleet. `κ` is a new knob and must be selected the way the deviation weight was
— by a probe measurement with a stated rule, not by chasing a payoff. A
mis-set `κ` freezes the actor at truthful, which is the failure V7 already
exhibits; the probe must therefore include a "no collapse" criterion, as
`select_v7` does for the quantity leg.

## 4. Adaptive anchor

**Proposal.** Replace the fixed `anchor_weight` with a multiplicative schedule
that is bounded away from zero:

```
w_t = w0 * clip(signal_t, lo, 1.0),   lo in (0, 1]
signal_t = f(mean |A| / (1 + σ_A))    # advantage magnitude per unit of noise
```

The anchor therefore weakens as a robust advantage signal appears and returns to
`w0` when it does not. Its two bounds are part of the design: `lo` keeps a floor
(the regulariser never disappears, so the policy cannot run away into the box's
far corners), and the cap keeps today's value as the maximum.

**Why not the v7 weighting.** `da_quote_map_v8.anchor_deviation` divides by the
v8 box `(150, 0.4, 900, 0.4)`; the discharge leg's denominator triples, so at a
fixed weight the same price deviation costs 1/9 of what it cost in v7. The
weight must be re-derived for the new box regardless of whether it is adaptive
(this round's recalibration, `M6_action_space.md`, selects `0.10` with a
gradient share of 0.472 and shows `0.50` collapsing the actor to truthful — the
collapse any adaptive rule must be tested against).

**What would decide it.** An ablation with the same seeds and the same budget
under four rules: fixed v7-style, fixed re-calibrated, adaptive with `lo = 0.25`,
adaptive with `lo = 1` (i.e. constant). The adaptive rule is accepted only if it
beats both fixed arms on the validation block *and* never leaves the actor at
truthful for a whole validation round. `NOT_TESTED`.

## 5. State-aware dynamic quoting

**Proposal.** Today the quote is a four-vector per block, re-declared 24 times
per day. The rule declares once, for the whole day (`第五十四条`；`附件六 说明 6`
requires both curves daily), and executes the cleared plan. A v8 policy could
emit a low-dimensional *day curve* instead: a small number of knots (for
example a base level plus morning/evening adjustments) interpolated to 96
points, conditioned on the day's own observed state (carry-in SOC, the price
history of earlier blocks, the forecast level).

Two consequences must be stated rather than hidden:

* the day curve is closer to the rule, but its learning signal is one action per
  day, not 24 — a 24-fold reduction in samples unless the environment keeps
  per-block execution rewards;
* a dynamic (state-dependent) *curve* and a fixed *level* must be separated in
  the ablation, or the result confounds "more commitment" with "more
  responsiveness".

**Dependency.** This needs an environment change (single declaration, D-day
execution), which this round's scope explicitly excludes. `NOT_TESTED`, and
blocked on the decision in §10.

## 6. CTDE multi-agent architecture

**Proposal.** Keep centralized training / decentralized execution, with three
modifications that follow from the fleet's symmetry:

1. **Shared critic with an agent embedding.** The four units are identical
   except for bus and SOC; a single critic over `(s_fleet, a_fleet)` with a
   learned agent id replaces four near-identical critics, cutting parameters and
   giving every unit four times the critic data.
2. **Permutation-invariant trunk.** A DeepSets-style encoder (mean over agent
   tokens) makes the critic's value invariant to the units' order, which is a
   true symmetry of the clearing and removes a spurious fitting target.
3. **Fleet-mean baseline.** Each actor's advantage subtracts the fleet's mean
   payoff change, so the actor learns its *relative* contribution instead of a
   common day effect — the multi-agent form of §1's pairing.

**Risk.** A shared critic can make agents' gradients collide (the same critic
parameters receive four actors' gradients). The mitigation is the shared-trunk
head-per-agent structure already used by the v7 critics; the proposal keeps that
shape and only shares the trunk.

## 7. The clearing MIP's non-smoothness

What the learner composes its gradient with:

* the clearing is a MILP — binaries select the leg of each unit and, where
  declared, the direction of the dual (`local_da_clearing.choose_directions`);
* the payoff is piecewise linear in the quote with kinks where a constraint
  activates and jumps where a binary flips (M3 measured the clearest one: the
  refusal switch at ~600-611);
* the price the unit is paid is itself a dual of the same MILP, so the payoff's
  derivative is a product of a decision and a shadow price, each of which
  changes discretely.

Consequences for actor-critic:

* **TD targets are noisy and biased at jumps.** A smooth MLP fitted with one
  sample per state averages across a discontinuity; near the switch its error is
  the jump size, not a modelling residual.
* **Finite differences are not a gradient.** A parameter sweep across a kink
  measures the average of two linear pieces, so a probe that nudges one quote
  entry can report a slope that no policy actually faces. This is why the v8
  calibration probe (`calibrate_dev_penalty_v8.py`) measures gradient *norms* at
  a fixed state and never selects on a payoff.
* **Exploration noise is part of the gradient.** The straight-through gate and
  the logit noise smooth the objective in expectation; reducing the noise raises
  the variance of the estimate rather than sharpening it.

The design response is exactly §1-§3: pair the arms to cancel the level, model
the spread to discount jumps, and let the ensemble's disagreement be the
uncertainty signal. A design that instead increases the critic's capacity
against a discontinuous target is fitting noise.

## 8. The CEM / CMA-ES offline comparison

**Purpose.** A derivative-free search on the same fixed days answers a question
no learning curve can: is the near-zero delta a property of the *market* or a
defect of the *learner*? CEM/CMA-ES never differentiates the clearing, so its
answer is a clean upper bound on what a quote policy can reach without gradient
information.

**Design.**

* Parameters: per unit, `(charge_price, discharge_price, quantity_fraction)`,
  optionally with a three-knot day curve — 12 to 24 dimensions.
* Objective: the fleet's payoff on one fixed validation day, paired with the
  truthful arm cleared on the same day, using the settlement ledger of
  `M4_model_fidelity.md`. No test or holiday day.
* Budget: population 32, 50 generations, i.e. 1600 cleared days per day. At the
  M2 replica's measured cost (~2 minutes per ten-day walk), a day is ~12 s, so
  one arm is ~5.3 h per day; three days is a single overnight job. The budget is
  declared and matched to the training run's episode count in the report, not
  left implicit.
* Constraints on the optimiser: quotes must pass
  `da_quote_map_v8.quote_curve_legal`; the distribution is initialized at the
  truthful vector; no early stopping on a payoff before 10 generations.

**Reporting rules.**

* The CEM optimum is an **offline bound**, on the same footing as
  `local_da_benchmark_v8.perfect_foresight`: it selects quotes using the day's
  realized payoff, so it is not executable.
* Report the quote vector it finds, not only its value. If the optimum is "ask
  above the day's ceiling and withdraw", the finding is that the only profitable
  action is refusal — which is what M3 measured for the static arms and must not
  be dressed up as dispatch optimization.
* Never use it for model selection on the test or holiday blocks.

**What would decide the next round.** If CEM on three validation days finds a
fleet delta well above 0 with moderate quote vectors, the learning pipeline has
headroom worth fixing. If it converges to the truthful vector or to refusal, the
action space and the settlement ledger are the binding constraints, and the next
round's work belongs in M4/M5 rather than in the learner.

## 9. What this design deliberately does not add

* No new observation features. Every proposal above changes the critic, the
  baseline or the anchor; none adds a feature the environment does not already
  measure, so the `OBS_V7` interface stays intact.
* No change to the reward's accounting. The research KPIs remain
  `pi_ai`, `pi_baseline`, `delta_pi`, `delta_pi_percent`,
  `p_delta_pi_positive`; §1-§3 change what the *learner* optimizes, never what
  is *reported*.
* No formal protocol change. V8 is a new candidate id and a new frozen manifest
  if and when it is launched; nothing here edits the live one.

## 10. Decisions required before implementation

| # | Decision | Evidence needed | Blocks |
| --- | --- | --- | --- |
| D1 | Paired arm inside the env, or paired critic only? | §1 variance measurement on a fixed buffer | §1, §2 |
| D2 | Ensemble size and `κ` selection rule | a probe measurement with a stated rejection rule | §3 |
| D3 | Anchor rule: fixed re-calibrated, or adaptive with a floor | the four-arm ablation of §4 | §4 |
| D4 | Single daily declaration vs per-block re-declaration | an env change and a rule-fidelity decision (M4 §6) | §5 |
| D5 | Shared critic vs per-agent critics | a parameter-count and variance comparison | §6 |
| D6 | CEM budget and the days it may read | this document's §8 budget, checked against the run cost | §8 |
