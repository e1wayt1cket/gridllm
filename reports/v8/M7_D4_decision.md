# M7 D4 decision record: declaration timing, reward anchor and action-box normalisation

Date: 2026-11-30. Status: **ADOPTED** (approved 2026-11-30). Scope: the design
decisions M7 §10 lists as D4, and the reward-reference question it leaves open.
This record changes no code, no environment, no reward formula and no frozen
manifest. It fixes *what* the v8 protocol will mean; the *how* is Phase 4 work
and needs its own review.

Verdict vocabulary as in `.claude/rules/reporting.md`. The six decisions were
approved on 2026-11-30 and are **ADOPTED**; the limits and `NOT_TESTED` items
remain in force. Evidence citations carry their own verdicts.

## 0. Decisions at a glance

| # | Decision | Recommendation | Status |
| --- | --- | --- | --- |
| D4-a | Declaration timing in the current v8 environment | per-block re-declaration, unchanged | ADOPTED |
| D4-b | The rule's D-1 single declaration | recorded as a fidelity gap, owned by M5-B | ADOPTED |
| D4-c | Differential-reward reference anchor | fixed **375** quote for the anchored agent | ADOPTED |
| D4-d | Policy quote target | not fixed; deviation from 375 is allowed and expected | ADOPTED |
| D4-e | Action-box normalisation | v8 dense box **900 (discharge) / 150 (charge)** | ADOPTED |
| D4-f | Deviation-penalty weight `lambda` | **not frozen**; re-derived in the Phase 4 reward review | ADOPTED |

The three objects — reward anchor, action box, penalty weight — are distinct and
must not be collapsed. §5 and §6 state why.

## 1. Declaration timing (D4-a)

**Decision.** The v8 environment keeps the current per-block re-declaration:
one quote vector per 4-period block, 24 blocks per day. This is the structure
every existing v8 measurement was made under, including the 90-day train
scan (`reports/v8/M5C5_train_baseline_check.md`).

**Scope.** This is a statement about the environment that produces the
training signal. It is not a claim that per-block re-declaration is the rule.
It is a deliberate fidelity compromise, recorded in D4-b.

**Why not change it now.** A single D-1 declaration is an environment change
(new observation of the day's states, one action per day, an execution
replay). Mixing that change into D4 would confound three simultaneous edits —
declaration timing, action reference and reward reference — and make a null
result uninterpretable. The rule change belongs to M5-B, after the reward and
the penalty are separately validated.

## 2. The D-1 fidelity gap (D4-b)

**Decision.** Record, but do not model, the rule's D-1 single declaration
(`第四十二条`, D-1 10:30 close; execution follows the cleared plan).

**Evidence.** M4 §0 item 4 (`FAIL`, measured in code): the rule declares once
and executes; the training environment re-quotes every 4 periods, so its
"96 points" are 24 windows of one day, not one day-ahead series. The 90-day
scan inherits the same structure.

**Consequence that must be stated in any v8 report.** A v8 policy is a
*re-declaring* policy. Its payoff is not the payoff of a D-1-declared day
curve, and no result here can be presented as if it were. The D4-a compromise
is the reason.

## 3. The 375 reference anchor (D4-c)

**Decision.** The training environment's differential reward subtracts the
payoff of an arm in which **the anchored agent declares the fixed v8 quote
`[0.0, 0.4, 375.0, 0.4]`** on the same window, with every other agent held at
its current (learned) bids. This is the same construction as v7's truthful
baseline, with the reference quote changed from truthful to 375.

**Why 375.** It is the sampled maximum of the train block's plateau and beats
484 on the full 90-day train block:

| Quantity | ESS17 | ESS9 | Evidence |
| --- | ---: | ---: | --- |
| 90-day mean, level 375 | 50.63 | 51.62 | `scan_train90.json` |
| 90-day mean, level 484 | 41.33 | 42.97 | same |
| 375 - 484 | **+9.30** | **+8.64** | same |
| 4-day proved re-clear, 375 - 484 | +12.00 | +13.08 | `proven_gap_train4.json` |
| 40 proved day clears, all `cleared`, 24/24 `OPTIMAL` | — | — | same |

The anchor is the **fixed-375 arm**, not the truthful vector and not the
484/493 validation-fitted peak. Using truthful as the reference measures the
policy against an arm the market dominates (v7's zero-bounded delta); using
484/493 anchors it to a level fitted on ten validation days and 14 CNY/day
worse on the train block.

**375 is a reference point, not a target.** The reward is
`payoff(policy) - payoff(agent at 375)`. A positive delta means the policy
earns more than the best measured *constant* quote on that day; it does not
mean 375 was wrong or that the policy must reproduce it. On days where 484
wins, the policy is allowed to beat the 375 reference by declaring something
else.

**What is fixed and what is not.** D4-c fixes the reference *quote*. It does
not decide whether the paired arm is cleared inside the environment or only
inside a paired critic — that is M7 D1 and remains open. It does not change the
reported KPI formula; it changes which reference arm the KPI names (§7).

**Caveats carried forward.**

- The 90-day means are at the default 1% MIP gap, not proved. Only four days
  were re-cleared at `MIPGap=1e-6`. The anchor comparison is a statistical
  reference, not an exact value.
- The anchor is a fleet-wide 375. The two units' per-month optima differ; a
  single value is a compromise, and that is acceptable for a reference.

### 3.1 The reference arm holds everything else fixed

The reference arm and the policy arm must differ in exactly one thing: the
anchored agent's quote. Phase 4 must hold identical, per block:

- the date and the window (`t_start`, `t_end`, roll horizon);
- the entering SOC (`prev_soc`);
- every other agent's quote (the current joint action);
- the market inputs and the clearing rules (same `window_day_v8`, same
  clearing call, same `gap_tolerance`, same settlement).

If any of these differs, the payoff difference attributes a market or state
change to the quote and invalidates the anchor.

**Code reality to reconcile.** v7 has two different reference constructions:
the environment's stored baseline clears **all** units at truthful
(`rl_da_env.py`, `step`), while the actor's advantage hinge replaces **only**
the anchored agent's quote (`rl_da_gate_v7.py`, `update`). The first is a
state-only offset and cancels in the advantage; the second matches the
formula above. D4-c adopts the second as the reference definition. Phase 4
must either (a) make the stored baseline match it, at one extra clear per
anchored agent per block, or (b) keep a state-only stored baseline and state
that the reference lives in the hinge. That is a Phase 4 decision, listed in
the plan; it does not reopen D4.

## 4. Plateau and seasonal limits (D4-c, D4-d)

**Decision.** The 375 anchor is frozen together with its limitation, stated in
one sentence in every report:

> The train block's optimum is the plateau 325-400, with 375 the sampled best;
> 375 and 325 are not distinguished.

**Evidence.** 90-day 375 - 325 is +0.61 (ESS17) and +1.88 (ESS9), inside the
plateau width. The per-month optimum runs 325-493 and the two units disagree in
several months (`reports/v8/M5C5_train_baseline_check.md` §3.3).

**Consequence for D4-d.** The policy's quote target is **not fixed**. A
state-dependent policy that moves between 325 and 484 is the research object;
a policy that reproduces 375 is a valid but uninteresting outcome. The
evaluation must report the policy's own declaration distribution, not only its
payoff, so a converged-to-constant policy is visible as such.

## 5. Action-box normalisation (D4-e)

**Decision.** The deviation regulariser and the exploration box use the v8
dense box `(900, 0.4, 150, 0.4)`, as implemented in
`src/da_quote_map_v8.py` — independent of the 375 reward anchor.

**Why separate.** The anchor asks "how much did this action earn against a
fixed reference?"; the box normaliser asks "how far is this action from
truthful, in standardised units?". They answer different questions on
different scales. The v8 dense box triples the discharge denominator
(300 -> 900), so the same absolute price deviation costs 1/9 of what it cost
in v7 (M6 §5). Reusing the v7 weight without re-deriving it would be a
silently weaker regulariser.

**Evidence.** M6 §5: the anchor is
`sum_i ((a_i - truthful_i) / dense_high_i)^2` plus the gate term; the box is
one constant `DENSE_BOX_HIGH`, read by the map, the spec, the sampler and the
anchor. `tests/test_da_quote_map_v8.py` and `tests/test_rl_spec_v8.py` pin it
(14 passed).

**What D4-e does not decide.** It does not fix `lambda` (§6), and it does not
widen the clearing band. The clearing band is `[0, 1500]` on the v8 path
(M5-A) and is a separate object from the exploration box.

## 6. `lambda` is not frozen (D4-f)

**Decision.** The deviation-penalty weight is **left unfrozen** until the
Phase 4 reward review re-measures it against the new reference.

**Why.** The M6 recalibration selected `0.10` with an anchor gradient share of
**0.472**, against a **0.50** cap — a margin of only 0.028. That measurement
was made with the truthful anchor and the v8 box. Changing the reference from
truthful to 375 changes the economic and anchor gradient balance the share is
computed from, so the recorded `0.472` cannot be assumed to survive. The
selection rule (`calibrate_dev_penalty_v7.select_v7`) is kept; the value is
re-derived, not inherited.

**What Phase 4 must measure.** The same gradient-share probe, with the 375
reference arm in place, reporting the anchor share and the quote spread at each
candidate weight, and the "no collapse to a constant" criterion M6 already
uses. A weight that leaves the actor at a constant quote for a whole
validation round is rejected regardless of its share.

## 7. Consequences to record

1. **Protocol change.** D4-c and D4-e change the training signal. Implementing
   them requires a new v8 candidate id and a new frozen manifest; nothing here
   edits the live `V7_candidate_009` set.
2. **Reporting vocabulary.** The reported `pi_baseline`, `delta_pi` and
   `p_delta_pi_positive` are re-referenced: `pi_baseline` now means the
   **fixed-375 arm**, not truthful. Every report must name the reference arm.
   The truthful arm stays as a separate control so v7-to-v8 comparisons remain
   possible.
3. **A reward is not a payoff.** The training anchor is a window
   counterfactual with the other agents at their learned bids; the reported KPI
   is the paired day clear of `counterfactual_eval`. They share a reference
   definition but are computed by different code paths and must not be
   conflated.
4. **No implementation in this record.** Phase 4 owns the environment, reward
   and penalty edits, and must be reviewed separately.
5. **Mandatory separation (acceptance item).** The training reward and the
   reported KPI stay on different code paths and must not be merged for
   convenience: the training anchor is the window counterfactual, the reported
   KPI is `counterfactual_eval`'s paired day clear. A change in Phase 4 or
   Phase 5 that makes one read the other is rejected. This is an explicit
   acceptance check, not an implementation preference.

## 8. Evidence

| What | Where |
| --- | --- |
| 90-day train block, 0 failures, 375-484 = +9.30/+8.64 | `reports/v8/M5C5_train_baseline_check.md`, `tmp/m5c3/scan_train90.json` |
| 4-day proved re-clear, 375-484 = +12.00/+13.08 | `tmp/m5c3/proven_gap_train4.json` |
| D-1 declaration gap | `reports/v8/M4_model_fidelity.md` §0 item 4 |
| Dense box and anchor recalibration | `reports/v8/M6_action_space.md` §2, §5 |
| The paired-arm, anchor and ensemble design space | `reports/v8/M7_algorithm_design.md` §1-§4, §10 |

## 9. Open and untested

- `NOT_TESTED` — the 375 anchor's effect on learning. No v8 policy has been
  trained; the anchor's identifiability and the critic's ability to order 375
  against nearby actions are unmeasured.
- `NOT_TESTED` — the re-derived `lambda` (§6). Depends on Phase 4.
- `NOT_TESTED` — per-block re-declaration's economic cost against a D-1 single
  declaration. The gap is recorded, not quantified.
- `BLOCKED` — M7 D1 (paired arm in the environment versus a paired critic) is
  not decided here; D4-c only fixes the reference quote.
- `INFERRED` — that a fixed-375 reference produces a more informative actor
  advantage than a truthful reference. It follows from the payoff spread in
  M5-C5, but the actor-side measurement is `NOT_TESTED`.
