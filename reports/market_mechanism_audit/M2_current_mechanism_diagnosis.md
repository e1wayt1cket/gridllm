# M2: Jiangsu day-ahead mechanism against the implemented simulation

Audit of the mechanism as it exists in the working tree on branch
`audit-remediation-2026-11-15`, protocol v7 candidate 009. Read-only: no source
file, frozen manifest, run directory or configuration was modified. No training
was launched.

Verdict vocabulary, as the audit brief requires: `已确认存在` (confirmed
present), `未发现问题` (no problem found), `存在差异但影响不明确` (difference
present, impact not established), `证据不足` (insufficient evidence). Each
finding also carries the reporting vocabulary of `.claude/rules/reporting.md`
(PASS / FAIL / NOT_TESTED / INFERRED / BLOCKED) beside its evidence.

## 0. The one answer first

**The mechanism does *not* lack usable strategy space. A legal, unilateral,
profitable declaration exists — ask the box ceiling on the discharge leg — and it
is worth `+30.4` to `+43.5` CNY/day per unit, positive for all four units on both
measured days and on 8 of 10 validation days for the unit measured over the wider
window. Candidate 009 converges to the truthful vector
because the actor loss cannot see a gain of that per-block size, and because the
anchor's unique minimum is truthful: the failure is in the optimisation
mechanism, not in the market.**

The brief asked which of five causes produced the convergence. Measured answer,
one line each:

| the brief's cause | verdict | evidence |
| --- | --- | --- |
| 1. the market itself has no usable strategy space | **refuted** | §6.1, §6.2, §6.3, §6.4: +30.4 to +43.5 CNY/day per unit, 57-82% of a unit's mean daily payoff; a rule-legal price-contingent declaration also earns a positive mean (+21.5 over four days) |
| 2. the simulation omits real-market strategy space | **difference present, not the cause**: the rule's initial-mode *plan* is missing, which is why "do not dispatch me" must be expressed as a high ask; that makes the deviation *harder* to find, not easier | §Q2 |
| 3. the quote action space is too narrow | **partly confirmed, not the cause of the convergence**: the box contains the winning action, so 009 could have found it; but the optimum sits *on* the box ceiling (300), so the space truncates how far the gain goes | §Q1, §4 |
| 4. "truthful" is mis-defined | **confirmed, and it is why the deviation pays**: the truthful ask is wear only (100 CNY/MWh), below the unit's true opportunity cost, so being dispatched less is worth money by itself | §Q5, §4 |
| 5. the RL algorithm cannot discover the gain | **confirmed, the operative cause**: the per-block advantage is 0.011-0.028 reward units against a hinge floor of 0.099-0.175, 3.5-16× above it | §Q8, §5 |

The measurements behind that:

1. **Every unit profits from asking the ceiling, alone, on both measured days.**
   `(0, 0.4, 300, 0.4)` — the box ceiling, a legal single-segment curve — gains
   ESS9 `+43.5`, ESS14 `+37.7`, ESS17 `+38.0`, ESS27 `+30.4` CNY/day on the
   unit's own ledger, with the fleet gaining `+36.6` to `+42.9`
   (`tmp/m2_exp_d2.json`). All four units together gain `+108.5` CNY/day. **The
   truthful declaration is not a Nash equilibrium.**
2. **The gain is a price effect plus a dispatch-avoidance effect, both measured.**
   On 2021-12-04 ESS17's revenue rose `+44.7` CNY while its throughput fell from
   0.72 to 0.59 MWh; on 2021-10-18 its revenue fell 39.5 CNY while its purchase
   and wear fell 48.4, netting `+8.9`. The unit is locally pivotal in 19/7/20 of
   96 periods, where one unit at the ceiling moves bus LMPs by up to
   13.1/0.003/14.4 CNY.
3. **The dominated directions are the ones the earlier reading tested.** Every
   *quantity* withdrawal loses for the deviator and hands the gain to its rivals
   (`discharge_quantity 0` costs ESS17 `−53.3` while its three rivals gain
   `+5.3/+11.0/+16.5`), and raising the declared *value of charging* loses
   `−6.3` to `−79.9` CNY/day, monotonically in the charge price (§6.1).
4. **Candidate 009's own record is consistent with a censored signal, not with
   an empty one.** Round 2 scores exactly `0.0` on all eight validation days
   (§6.0), and the deviation's per-block advantage — `+38.02 CNY/day ÷ 24 ÷ 100
   = 0.016` reward units — is within the range the handoff's own headroom note
   measured (≤0.019). That note is right about the magnitude and wrong about the
   interpretation: in money the headroom is 20-70% of a unit's daily payoff; in
   reward units it is noise.

So: the convergence is real and the mechanism is not empty. The one-paragraph
version is that the reward divides a day's economics by 100 and normalises per
block, the hinge floor was calibrated to critic noise on that scale, and the
economic signal sits a factor of 3.5-16 below the floor. §Q8 carries the
gradient arithmetic; §7 carries what to do about it.

## 1. The mechanism as implemented

| element | value | where |
| --- | --- | --- |
| horizon | 96 periods × 15 min, 24 blocks of 4 committed periods | `src/rl_da_env.py` (`BLOCK_SIZE`, `N_BLOCKS`), `src/local_da_days.py` (`DT_HOURS`) |
| clearing window | 20 periods (4 committed + 16 lookahead) | `rl_da_env.ROLL_HORIZON` |
| fleet | 4 units × 0.4 MW / 1.6 MWh at buses 9, 14, 17, 27 | `src/local_da_contracts.py:12-19`, `local_da_days.STORAGE_BUSES` |
| storage physics | η=0.92 both legs, SOC∈[0.1,0.9], SOC₀=0.5, wear 100 CNY/MWh | `local_da_contracts.py:12-19` |
| terminal SOC | free; the last block values the endpoint at the last external price | `local_da_days.py:83` (`terminal_soc_equal=False`), `rl_da_env.py` inventory term |
| gateway | 3.0 MW scheduled import, 1.0 MW emergency at +250 CNY/MWh, 2.5 MW export | `local_da_contracts.py:97-100` |
| voltage band | 0.93-1.07 pu | `local_da_contracts.py:58-59` |
| dispatch | exact complementary MIP with a charge/discharge binary, then a direction-fixed continuous pricing solve | `src/local_da_clearing.py:94-96`, `:198-199`, `choose_directions` |
| price | LMP = dual of active balance ÷ dt | `local_da_clearing.py:247` |
| settlement | revenue − purchase − wear + inventory, all at the bus LMP | `src/local_da_accounting.py:135-164` |
| action | `storage_quote_v5`, 4 entries, box [0,150]/[0,0.4]/[0,300]/[0.4], truthful (0, 0.4, 0, 0.4) | `src/rl_spec_v7.py:25-36` |
| action map | 6 logits per unit: 2 gates + 1 price + 1 quantity per leg; `linear_core_v1` on an open gate | `src/da_quote_map_v5.py:30-84` |
| observation | `v7_12d`: SOC, own-bus last/mean LMP, block position, opponent deviation mean/spread, EMA deviation, price trend, persistence forecast | `rl_spec_v7.py:61-81`, `src/rl_env.py:626-656` |
| reward | differential payoff vs a truthful re-clear of the same window, C2 potential shaping, ÷100 | `src/rl_da_gate_v7.py:351-365`, `src/c2_reward.py` |
| actor loss | `−ReLU(advantage − δ_eff)` + 0.01·(quote anchor + gate anchor) | `rl_da_gate_v7.py:514-532` |
| δ_eff | `clamp(twin_weight·|Q1−Q2|, min=max(hinge_delta, TD residual))` | `rl_da_gate_v7.py:264-276` |

## 2. Rule → code mapping

Source of the rule text: `output/text/jiangsu_spot_market_rules_v2_2.txt`, 4,998
lines, extracted from a local PDF whose sha256 is recorded in
`output/text/jiangsu_spot_market_rules_v2_2_extraction.json` (141 pages,
133,054 characters, 2 pages manually transcribed, equations and complex tables
explicitly marked "refer to the original PDF"). **The article prose is
available; the equations in 附件二 are not faithfully extracted, so no finding
below rests on an equation's layout.** The provenance is a local PDF, not a
re-fetched official document: M1 recorded the official download as unavailable,
so the text's authenticity chain is weaker than a first-party copy. `证据不足`
applies to any claim that depends on the V2.2 text differing from V2.1 in a way
M1 could not verify.

Three items M1 recorded as BLOCKED are answerable from this text, and must be
reconciled with M1 rather than silently replaced:

| M1 item | M1 status | what the V2.2 text says | new status |
| --- | --- | --- | --- |
| R-47 storage segment-count limit | BLOCKED | 附件六 第六节 说明 4: `报价段数 N≤10` | PASS (answered) |
| R-48 storage SOC declarations | BLOCKED | 附件六 第六节 declares only the two 96-point price curves; SOC parameters are 运行参数 under Art. 24, not per-day declarations | PASS (answered: no daily SOC declaration) |
| R-49 storage day-ahead settlement price | BLOCKED | Art. 159: `电网侧储能充放电以机组（场站）所在节点电价作为现货市场结算价格` | partial: the *price* is answered (station node price); the leg-by-leg sign convention for charging is still 证据不足, since 附件五 carries no storage-specific charge term |

| rule | requirement | code | verdict |
| --- | --- | --- | --- |
| Art. 17 | full-quantity bid, centralised optimisation, social-welfare objective, SCUC/SCED | `local_da_clearing.py:86-194` minimises cost of service with fixed demand, which is welfare with a constant term | 未发现问题 |
| Art. 21 | 96 clearing periods, 15 min each | 24 blocks × 4 = 96, dt 0.25 h | 未发现问题 (PASS) |
| Art. 23 | declaration is metering-point power and a CNY/MWh energy price, tax-paid, excluding transmission/distribution, funds and ancillary | prices are CNY/MWh; no transmission, fund or tax component is modelled | 存在差异但影响不明确 (the simulated price is a pre-network-tariff energy price only) |
| Art. 24 | operating parameters are the clearing's default parameters, changed by procedure | `StorageUnit` defaults; the gateway/voltage constants are project values | 存在差异但影响不明确 |
| Art. 42-43 | declaration closes D-1 10:30; a missing declaration defaults to a declared default bid | a closed loop always has a declaration; no default-bid path | 存在差异但影响不明确 (immaterial for the research question) |
| Art. 45 | declared price ∈ [0, 1500] CNY/MWh | box is [0, 150] charge / [0, 300] discharge; the map never reaches a bound exactly | 已确认存在 (box strictly narrower than the rule) |
| Art. 54 | storage declares a charge and a discharge **curve** per day: first segment starts at 0, last segment ends at rated capability, segments contiguous, charge price non-increasing, discharge non-decreasing, discharge minimum > charge maximum, step ≥ 0.1 MW, N ≤ 10 | one segment per leg per block; quantity may be declared below rated (0-0.4); no cross-leg price ordering | 已确认存在 |
| Art. 54 (initial mode) | in the initial mode the station declares a charge/discharge **plan**, scheduled after a security check | the declared price is cleared economically as a marginal-cost filter | 已确认存在 |
| Art. 94 | in the initial mode storage may stay out of RT clearing, follows its DA plan after security check, is a boundary condition, settles at its node price | no RT market exists; the DA award is executed exactly | 未发现问题 (for storage; see Art. 159) |
| Art. 159 + 附件五 | DA leg at the DA node price; actual-vs-DA deviation at the RT node price; energy fee includes market-operation fees | DA leg at the bus LMP; deviation and fees absent | 存在差异但影响不明确 (zero deviation under Art. 94's initial mode; fee exclusion is a level shift) |
| 附件二 (13) | active power within 25%-100% of rating | 0-0.4 MW, including zero and arbitrarily small | 已确认存在 (relaxed) |
| 附件二 (14) | SOC recursion with efficiency; SOC within bounds; **day-end SOC = initial SOC** | η=0.92 and [0.1,0.9] match; the endpoint is free | 已确认存在 (deliberate research design, declared in `.claude/rules/model_constraints.md`) |
| 附件二 (15) | minimum continuous charge/discharge 30 min | none | 已确认存在 (relaxed) |
| 附件二 (16) | ≤3 charge/discharge transitions, ≤2 cycles per day | none; a 100 CNY/MWh wear cost is the only proxy | 已确认存在 (relaxed) |
| (states) | charge and discharge states are exclusive | binary disjunction in the exact solve; fixed directions in the pricing solve | 未发现问题 (PASS) |

## 3. Eight conclusions

### Q1 Is the 4-entry `storage_quote_v5` box rule-consistent?

**已确认存在** — three inconsistencies, in decreasing order of consequence.

1. **The box admits declarations 附件六 说明 3 forbids.** With one segment per
   leg, that note's `放电最低报价高于充电最高报价` requires
   `discharge_price > charge_price`. The two entries are independent in
   `rl_spec_v7.py:30-33` and in `da_quote_map_v5.py:70-73`, so the box contains
   `(charge_price=150, discharge_price=0)`. Worse, the project's own
   **truthful vector (0, 0.4, 0, 0.4) violates the same note**: with
   `charge_price = discharge_price = 0` the discharge minimum does not exceed
   the charge maximum. The reference point every delta is measured against is
   not a rule-legal declaration.
2. **The quantity entries can end the curve below rated power.**
   `附件六 说明 1` requires `最后一段报价的终点出力应等于最大充/放电能力`, and
   Art. 54 requires the first segment's endpoint to be at least 25% of rated
   power. The box allows any `quantity ∈ [0, 0.4]` (`rl_spec_v7.py:31,33`), so
   every withholding declaration is a curve whose last endpoint is below the
   unit's rating, and any quantity below 0.1 MW is below the rule's minimum
   segment. Under a single-segment reading the only legal quantity is the rating
   itself (0.4 MW).
3. **The price box is far narrower than the rule's, and it binds.** Art. 45
   permits 0-1500 CNY/MWh; the box stops at 150 for the charge leg and 300 for
   the discharge leg. Because the clearing charges a storage award
   `discharge_price + 100` (`local_da_clearing.py:138-141`), the highest offer
   the box can express is 400 CNY/MWh against a local price range of 105-393 and
   an emergency-tranche ceiling near 641. That ceiling is *not* what blocks the
   strategy — the box can express the profitable move, and §6.1 measures the
   optimum **at** the 300 bound — but it is a boundary of the simulation's action
   space, not of the rule's, so the size of the gain is a lower bound.

What is consistent: two curves (one per leg) and one segment (within `N ≤ 10`);
the first segment starts at 0 trivially; the monotonicity conditions are vacuous
for a single segment. The map's own behaviour (`da_quote_map_v5.py:12-16,70-73`)
means a **closed gate posts (price 0, quantity 0.4)** — the truthful vector — so
the gate is a "reset to truthful" switch, not a withholding switch. Withholding
is only expressible through the quantity entry of an open gate, and that entry
is the one the rule forbids moving. The map never clips: `g(z) ∈ (0,1)`
(`da_quote_map.py:54-70`), so an open gate can declare neither exactly 0 nor
exactly the cap, and no policy output is ever silently clipped — the reachable
set is a strict subset of the box.

### Q2 DA/RT linkage (Art. 94) and the 96×15-min structure

**未发现问题 for storage; 已确认存在 for the wider market.**

- Art. 94's initial mode explicitly allows a storage station to stay out of RT
  clearing, following its DA plan after a security check, as a boundary
  condition, settling at its node price. The simulation has no RT market at all
  (`src/local_da_*`; the two-settlement path exists only in the legacy GridLLM
  engine, not in the v7 local market), and its DA award is executed exactly, so
  `Q_actual = Q_DA` and the RT deviation term of Art. 159 is identically zero.
  For a storage unit in the initial mode this is consistent with the rule.
- Real-time arbitrage is therefore **absent by design, and its absence is
  rule-consistent**. It is still a genuine reduction in strategy space relative
  to a two-settlement storage participant, because there is no way to monetise
  a forecast error or a deviation position.
- The 96×15-min structure is exact: 24 blocks of 4 committed periods.
- The DA "plan" the rule lets the station declare is not what the simulation
  clears. The simulation clears the declared *price*, with quantity as an upper
  bound (`local_da_clearing.py:109`). Under Art. 54's initial mode the station's
  own plan is the schedule and the security check can only constrain it, so the
  strategy-relevant decision in the rule's initial mode is *when to charge and
  discharge*, not *what price to post*. The simulation therefore makes "do not
  dispatch me in this period" expressible only as a high ask — a coarser device
  than the rule's plan, and the one the measured deviation is made of (§4).

### Q3 Clearing accuracy and whether this is a real strategic environment

**未发现问题 on the arithmetic; 已确认存在 on the strategic structure.**

- Every declared entry is used: quantities bound the legs
  (`local_da_clearing.py:109`), prices enter the objective
  (`:138-141`), both legs are cleared with an exclusivity disjunction
  (`:94-96,130-133`), the network is a LinDistFlow cone model with voltage
  bounds, and the LMP is the marginal cost of an extra MW at the bus
  (`:247`). The pricing solve is continuous by construction (`:198-199`), so
  duals exist.
- The declared price is **not** a payment. `unit_cash`
  (`local_da_accounting.py:149-163`) pays `LMP × discharge`, charges
  `LMP × charge`, subtracts 100 CNY/MWh on both legs and values the endpoint.
  The declared price appears only in the clearing objective. A declared price is
  therefore a dispatch filter, exactly as
  `docs/2026-11-25-truthful-headroom.md` states — but that note's next sentence,
  "closing a gate withholds the leg entirely", is wrong: a closed gate posts
  price 0 and full quantity (`da_quote_map_v5.py:70-73`), i.e. the truthful
  vector.
- It is a real multi-agent clearing, not a fixed-price environment: experiment D
  (§6.3) measures one unit's declaration moving the other units' settled
  payoffs.
- The strategic content is real, and it comes from the network rather than from
  the gateway. Measured on 2021-12-06: bus LMPs span 105-393 CNY/MWh, the
  emergency tranche is marginal in 7 of 96 periods at `external + 250`, and a
  network shadow price is marginal in 20. In the shadow periods the fleet's own
  ask sets the price its bus is paid, and one unit at the box ceiling moves bus
  LMPs by up to 14.4 CNY (38 periods by more than 1 CNY). The unit is a price
  taker in the gateway periods and a local price maker in the shadow periods;
  the second is enough to make the ceiling ask profitable (§6.1, §6.3).

### Q4 Storage physics against 附件二

**已确认存在** — the simulation's feasible set is strictly larger than the
rule's, on four of seven constraints.

| 附件二 | rule | simulation | effect |
| --- | --- | --- | --- |
| (13) | 25%-100% of rated active power | 0-0.4 MW | allows arbitrarily small awards and 15-min reversals the rule forbids |
| (14) | η-weighted SOC recursion, SOC∈[min,max], **day-end SOC = initial SOC** | η=0.92, [0.1,0.9], **endpoint free** | removes the cycling obligation; the endpoint becomes an asset valued by the settlement, which is the project's declared research design |
| (15) | ≥30 min continuous charge or discharge | none | allows 15-min flips |
| (16) | ≤3 transitions, ≤2 cycles/day | none; 100 CNY/MWh wear is the only brake | allows more cycling than the rule |
| states | charge/discharge exclusive | binary disjunction | consistent |
| units | 15-min energy conversion | dt = 0.25 h | consistent |

Direction of the bias matters: every relaxation *widens* the simulated legal
set, so a claim that the simulation under-uses strategy space cannot be blamed
on missing physics. The one relaxation that could create profit — free terminal
SOC valued at the last external price — is also the one that makes an 08:00-24:00
energy position worth money, and the settlement does pay it
(`local_da_accounting.py:152-158`).

### Q5 Is "truthful" really truthful?

**存在差异但影响不明确 to 已确认存在** — the vector is a *project convention*, and
it is neither the rule's legal declaration nor the unit's true marginal cost.

- Source: `rl_spec_v7.py:34-35` and `local_da_days.TRUTHFUL_QUOTE` declare
  `(charge_price 0, charge_quantity 0.4, discharge_price 0, discharge_quantity
  0.4)`, documented as "no premium, full availability"
  (`rl_spec_v7.py:23-24`).
- Economic meaning: the clearing charges an award
  `(discharge_price + wear)·dis + (wear − charge_price)·ch`
  (`local_da_clearing.py:138-141`). At truthful prices the fleet's offer is
  exactly its wear cost, 100 CNY/MWh. So "truthful" means *bid your wear cost
  and offer your whole rating* — i.e. marginal-cost bidding under the assumption
  that stored energy has no opportunity cost.
- That assumption is the substantive issue. A discharge in period t costs the
  unit its wear plus the option value of the energy it gives up. The
  opportunity value is the best later price it could have earned, which in a
  window with SOC 0.1-0.9 and a 0.4 MW rate is frequently well above 100. A
  genuinely truthful bid would be `wear + SOC shadow price`, so the declared
  price 0 is a *lower bound* on the unit's true marginal cost: it understates
  the cost of the scarce state, and by the standard uniform-price result it
  invites over-dispatch into cheap periods.
- Whether that over-dispatch actually costs money is a measurement, not an
  argument, and it is what experiment B's `refuse_below` arms test (§6.2). It
  does: a reserve price above 300 — declining to sell until the realized price
  has cleared dear enough — is the strongest legal rule the audit found
  (`+21.5` CNY/day over four days), and a flat cheap ask of 150 loses `9.6` on
  one day and `50.4` on another. The reference declaration understates the
  unit's cost, and the fee for it is measured.
- The two gates (`da_quote_map_v5.py:5-16`) select whether a leg's price and
  quantity are "active" at all. A closed gate collapses the leg to the truthful
  vector, so the gate is a reset switch and an absorbing action: once closed,
  the quote-leg gradients are zeroed and only the gate anchor has any pull.

### Q6 Settlement and reward consistency (Art. 159, 附件五)

**已确认存在** on the chain; the missing pieces are quantified, not assumed.

| 附件五 term | rule | simulation | difference |
| --- | --- | --- | --- |
| DA energy leg | `Q_DA · P_DA_node` | `LMP · discharge − LMP · charge` | consistent in form |
| RT deviation leg | `(Q_actual − Q_DA) · P_RT_node` | absent; `Q_actual = Q_DA` by construction | zero under Art. 94's initial mode |
| start-up / shutdown / mechanism / mid-long-term | various | absent (no such contracts) | level shift only |
| market-operation fees, cost compensation, imbalance allocation | included in the participant's bill | absent | level shift; not modelled at all |
| wear / degradation | not a settlement term; a cost is a cost | 100 CNY/MWh deducted | an internal cost parameter, which must never be presented as a market quantity (`CLAUDE.md`) |
| inventory | not a settlement term | endpoint × last external price | project valuation of the terminal asset, `已确认存在` as a difference |

Measured ledger, candidate 009 validation round 2 (the recorded artifact, not a
recomputation): fleet delta exactly `0.0` on all eight days
(`runs/MIN_local_da_v7_c009_seed71/eval_history.json`, round index 1), where
each day's delta is `fleet payoff − fleet payoff of the truthful re-clear of the
same windows`. The trainer's reward is not this number: it is
`(payoff − truthful-from-here payoff)/100` per unit per block, plus C2 shaping,
and both arms share the policy's own SOC trajectory (`rl_da_env.py:343-381`).
A reward is not a payoff; the delta above is the payoff-side number.

### Q7 Is the multi-agent interaction real, and what explains ESS17's −46.3?

**未发现问题 that interaction exists; the −46.3 figure is NOT_TESTED as an
explanation.**

- Experiment D (§6.3) applies the same declaration to one unit and then to all
  four, and records every unit's per-day delta in both arms. In the single arms
  the non-deviating units' payoffs move by `−2.09` to `+5.16` CNY/day, so one
  unit's declaration does reach the others — through the LMP path, since the
  clearing itself is a joint optimisation. The symmetric arm (hold one unit
  truthful, move the other three) was not run: the coupling magnitude it would
  report is bounded by the single-arm rival deltas above. `NOT_TESTED` as a
  separate measurement.
- ESS17's recorded residual loss of −46.3 CNY/day (candidate 007's minimal run,
  §"Open items" 5 of `docs/2026-11-25-v7-handoff.md`) was *inferred* as market
  coupling and, per this audit's measurements, is not explained by a coupling
  channel of that size: the coupling measured in §6.3 is an order of magnitude
  smaller. The more likely explanation is that the figure is a *round-3 partially
  trained policy's* deviation loss on its own quotes, i.e. an own-action loss.
  The figure cannot be attributed without re-running that policy's declarations
  through this replica, which was not done. `BLOCKED` until it is.

### Q8 Why candidate 009 returned to the anchor

**已确认存在 as an algorithm property; the market-side reason is §4.** Three
mechanisms, in order of decisiveness:

1. **The hinge is floored above the achievable advantage.**
   `_advantage_threshold` (`rl_da_gate_v7.py:264-276`) returns at least the
   critic's own TD residual on the batch, measured at 0.099-0.175 reward units
   (`docs/2026-11-25-v7-handoff.md`). The measured advantage of the *winning*
   deviation is `+30.4` to `+43.5` CNY/day per unit, i.e. 0.011-0.028 reward
   units per unit-block (`§6.3`); the handoff's own note measured ≤0.019. The
   hinge `−ReLU(advantage − δ_eff)` (`:514-518`) is therefore identically zero
   for every sample whose advantage is economic rather than critic noise, and
   the actor receives no economic gradient at all. This is the operative cause:
   the gain is 3.5-16× below the floor.
2. **The anchor's unique minimum is the truthful vector.**
   `_anchor_tensor` (`:237-249`) is `Σ((quote − truthful)/high)²` and
   `_gate_anchor` (`:251-262`) is `Σp_gate²`. Both are zero exactly at the
   truthful declaration with both gates closed, and positive everywhere else. In
   the absence of an economic gradient, gradient descent on
   `0.01·(anchor)` converges to that point and stays.
3. **The closed gate is an absorbing action.** With a closed gate the quote
   branch collapses to the truthful vector and its gradient with respect to the
   quote logits vanishes (`da_quote_map_v5.py:70-73`); only the gate anchor's
   bounded gradient remains. Once the gates are closed and the quotes are
   truthful, both the anchor and the (inactive) hinge are zero, so the fixed
   point is exact — which is what round 2's exactly-`0.0` delta on all eight days
   shows.

A gradient-share estimate, from the frozen configuration rather than a batch:
with `anchor_weight = 0.01` (`rl_da_gate_v7.py:90`; the v7 actor loss carries no
separate deviation penalty — `rl_td3.deviation_penalty` is not used by this
trainer), an anchor term normalised to at most 4 (four entries each ≤1), the
anchor's pull at a normalised distance u from truthful is `2·0.01·u = 0.02·u`,
against a hinge gradient of exactly 1 whenever it is active. **The floor, not
the anchor weight, is what suppresses the economic term**: if the hinge were
active at the measured advantage (0.011-0.028), a gradient of 1 would dominate
the anchor and the policy would move. It does not move because the floor is
≥0.099, 3.5-16× the largest economic advantage. The anchor is nevertheless
load-bearing in
the other direction: the trainer's own comment records that without it the
near-flat quantity gradient drives the quoted quantity to zero within 240
updates and the fleet delta falls 5.8×, i.e. the anchor is what keeps the policy
from a corner collapse the critic cannot see either.

## 4. Strategy-space diagnosis

**There is a profitable strategy, and it is one-dimensional: raise the
discharge ask.** The earlier reading of this audit — "inframarginal in every
period, so truthful is weakly dominant" — was wrong, and the measurements in
§6.1, §6.3 and §6.4 replace it. Why it was wrong:

1. Settlement is at the bus LMP, not at the declared price
   (`local_da_accounting.py:149-151`), so the ask is not what the unit is paid.
2. The ask is nonetheless a *price* lever wherever the unit is marginal: the
   LMP is the marginal cost of one more MW at the bus
   (`local_da_clearing.py:247`). Where the binding constraint is a network
   limit, the last unit inside the constraint sets the price its neighbours are
   paid, so a 0.4 MW unit at the right bus is a local price maker, not a taker.
3. The marginal source was measured at the slack bus, three days, 96 periods
   each (`tmp/m2_marginality.json`): external price in 74/89/69 periods,
   emergency tranche in 3/0/7, and a network shadow price in **19/7/20**. In
   those shadow periods the fleet is pivotal, and one unit asking the box
   ceiling moves bus LMPs by up to 13.1 / 0.003 / 14.4 CNY (more than 1 CNY in
   3 / 0 / 38 periods).
4. Two effects then pay, and both are measured. Where the unit is pivotal, the
   higher ask lifts the price it is paid by more than the volume it loses —
   ESS17's revenue rose `+44.7` CNY on 2021-12-04 while its throughput fell from
   0.72 to 0.59 MWh. Where it is not pivotal, it simply sells less, and
   "selling less" is worth money because the truthful ask (wear only, §Q5)
   prices the unit below its true opportunity cost: on 2021-10-18 ESS17's
   revenue *fell* 39.5 CNY while its purchase and wear fell by 48.4, netting
   `+8.9`.
5. Neither effect needs the quantity entries or a rule violation:
   `+30.4` to `+43.5` CNY/day per unit, positive for all four units on the
   two-day sample and on 8 of the 10 sampled validation days (§6.1, §6.3,
   §6.4). The direction is one-dimensional; its sign is not day-invariant.
   On the days the fleet is already paid well, any ask above zero loses (§6.2),
   so the mean is not a per-day guarantee.

The optimum sits **at the box ceiling** (`discharge_price = 300`), which is why
§Q1's third inconsistency is load-bearing rather than cosmetic: the rule allows
1500, so the discovered optimum is a boundary of the simulation's action space,
not of the market's.

What is dominated, and therefore what the earlier reading did get right:

| channel | condition | status |
| --- | --- | --- |
| Withhold **volume** (quantity entry) | the unit forgoes margin it would otherwise earn | **lost**: every quantity arm is negative for the deviator and positive for its rivals (§6.1) |
| Raise the declared **value of charging** | the unit is then dispatched into windows it would rather not fill, and pays the bus LMP | **lost**: −6.3 to −79.9 CNY/day, monotone in the charge price (§6.1) |
| Raise the discharge **ask** | the unit is locally pivotal, or its true opportunity cost exceeds wear | **wins**: +30.4 to +43.5 CNY/day, maximised at the box ceiling (§6.1, §6.3) |
| Terminal-energy positioning | endpoint valued at the day's last external price | no separate gain: the endpoint hits `soc_min` in both arms of the measured pair, so the inventory term is `−224.0` CNY in both |
| Rule-legal 10-segment curve with output-dependent prices | a finer declaration than one scalar per leg | untestable in this box: the box cannot express it |

The rule-legal single-segment set is 2-dimensional —
`{(cp, 0.4, dp, 0.4) : 0 ≤ cp ≤ 1500, cp < dp ≤ 1500, cp < 150, dp < 300}` — while
the box is 4-dimensional. Three of the four entries are pinned by the rule, so
the simulation's box is simultaneously *too wide* (it contains rule-illegal
declarations) and *too narrow* (its price ceiling is 27% of the rule's) for the
question the project is asking.

## 5. Candidate 009: market, simulation, algorithm

| bucket | finding | evidence |
| --- | --- | --- |
| **market** | a profitable, legal, unilateral strategy exists and is worth `+30.4` to `+43.5` CNY/day per unit — 57-82% of a unit's mean daily payoff. It is a price strategy: ask the box ceiling on the discharge leg. Truthful is not a Nash equilibrium | §4, §6.1, §6.3, §6.4 |
| **market** | the profit has two components, both measured: setting the price where the unit is locally pivotal, and avoiding unprofitable dispatch where it is not. The second exists because the truthful ask prices the unit at wear only | §4, §Q5 |
| **simulation** | the box ceiling (300) is where the optimum sits, while Art. 45 allows 1500, so the action space truncates the profitable direction; how much more lies beyond it is `NOT_TESTED` | §Q1, §4 |
| **simulation** | the simulation omits the rule's initial-mode "plan" decision, so "do not dispatch me" has to be expressed as a high ask rather than as a schedule | §2, §Q2 |
| **simulation** | the simulation omits forward-looking price information beyond `block_pos` and EMA persistence (`rl_env.py:641`), and three of the twelve observation dimensions are identically zero for a battery fleet (`rl_spec_v7.py:54-60`; the load/RE ratio is `0/max(0,1e-6)`). This limits *time-shift* strategies; it does not limit the ask strategy, which needs no forecast | `rl_spec_v7.py:61-81`, `rl_env.py:679-694` |
| **simulation** | the legal set is wider than the rule's on four Attachment-2 constraints, so no missing-physics story explains the convergence | §Q4 |
| **algorithm** | the hinge floor (≥0.099 reward units per unit-block) is 3.5-16× the measured per-block advantage of the winning deviation (0.011-0.028), so the actor's economic term is dead on arrival | §Q8, §6 |
| **algorithm** | given a dead hinge, the anchor + gate anchor hold the truthful fixed point, which is the intended regularised behaviour under a flat Q surface — but the surface is flat only because the floor censored the signal | §Q8 |
| **algorithm** | today's protocol cannot distinguish "no headroom" from "headroom below the critic's noise". It read the second as the first; only the offline settlement ledger in §6 separated them | §0 |

## 6. Experiments

All five run offline on a replica of the training protocol's own walk, not on a
modified environment. The replica's window sequence, commit horizon, settlement
function and inventory term are the pinned ones
(`local_da_days.window_day`, `local_da_clearing.ClearingModel`,
`local_da_accounting.unit_cash`); only the 24-block loop is restated, because
`rl_da_env` imports torch and the interpreter that carries Gurobi and pandapower
on this machine has no torch.

Reproduce with:

```bash
export PYTHONPATH="src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype"
PY=./output/runtime/load_market_20261113/Scripts/python.exe
M2=reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype
$PY $M2/m2_window_replica.py verify runs/MIN_local_da_v7_c009_seed71/eval_history.json 8 1
$PY $M2/m2_marginality.py 2021-12-04,2021-10-18,2021-12-06 tmp/m2_marginality.json
$PY $M2/m2_experiments.py --experiment a --days 2021-12-04,2021-10-18 --out tmp/m2_exp_a2.json
$PY $M2/m2_experiments.py --experiment b --days 2021-12-04,2021-10-18 --out tmp/m2_exp_b.json
$PY $M2/m2_experiments.py --experiment b --days 2021-12-21,2021-12-25 --out tmp/m2_exp_b2.json
$PY $M2/m2_experiments.py --experiment d --days 2021-12-04,2021-10-18 \
    --vector 0,0.4,300,0.4 --out tmp/m2_exp_d2.json
$PY $M2/m2_experiments.py --experiment e \
    --days 2021-10-18,2021-11-12,2021-12-04,2021-12-06,2021-12-07,2021-12-08,2021-12-14,2021-12-21,2021-12-25,2021-12-30 \
    --vector 0,0.4,300,0.4 --unit ESS17 --out tmp/m2_exp_e.json
$PY $M2/m2_experiments.py --experiment c --inputs tmp/m2_exp_a2.json,tmp/m2_exp_b.json,tmp/m2_exp_e.json \
    --out tmp/m2_exp_c.json
python $M2/m2_q8_offline.py tmp/m2_q8_offline.json
```

(`python`, not `$PY`, for the last line: the loss arithmetic needs torch.)

Dates are validation-block members (`split.json`, block `validation`); no test or
holiday day was touched. No seed is involved on the declaration side — the arms
are deterministic policies — and the one stochastic arm cited from the project's
own record used seed 7 over 18 days.

### 6.0 Replica verification (prerequisite, `PASS`)

`m2_window_replica.py verify ... 8 1` re-clears eight validation days under the
truthful declaration and compares each unit's day payoff against the recorded
`G_b1` of candidate 009's round 2. **Worst absolute gap: 1.42e-14 CNY** across
32 unit-days (`tmp/m2_verify_round2.json`). The replica is the protocol's
ledger, not an approximation of it.

Along the way: `2021-11-12` clears to `−373.296` CNY under truthful quotes and
matches the recorded `G_b1`, although round 1 of the same run recorded a
`PRICE_SOLVE_FAILED` abort for it. The abort is quote-dependent, not a property
of the day — a P2 item for the contract's aborted-day accounting.

The settled day total under truthful quotes, by unit (CNY/day, both legs at the
bus LMP, wear at 100 CNY/MWh, endpoint at the last external price, RT deviation
identically zero, no fees):

| day | ESS9 | ESS14 | ESS17 | ESS27 | fleet |
| --- | --- | --- | --- | --- | --- |
| 2021-12-04 | 135.88 | 149.28 | 149.91 | 147.92 | 583.00 |
| 2021-10-18 | −45.63 | −50.19 | −43.41 | −42.58 | −181.81 |
| 2021-12-14 | — fleet only — | | | | −441.53 |
| 2021-12-06 | — fleet only — | | | | −343.06 |

The fleet can be loss-making on a whole day at the truthful declaration, and the
loss is identical across four identical units to within a few CNY. That is a
property of the day's price path (charging into a falling or flat curve) — but it
is not irreducible, which is what §6.1 to §6.3 measure: the same days become
less loss-making (`+14.65` on the `−181.81` day) and the profitable day more
profitable (`+71.15`) under a single unit's ceiling ask. An earlier draft of
this audit asserted that no declaration inside the box could change the day's
LMP path; one unit at the ceiling moves bus LMPs by up to 13.1 and 14.4 CNY, and
that is precisely the channel that pays.

### 6.1 Experiment A — one unit's declaration moves

`ESS17`'s entries are perturbed one at a time from the truthful vector, with the
other three units truthful. The quantity entries are swept over
{0, 0.25·high, 0.5·high, high}; the price entries likewise. All twelve arms are
fully paired on both days (no aborted clear, `n_days = 2` in
`tmp/m2_exp_a2.json`). Baseline: fleet `582.999` CNY on 2021-12-04 and
`−181.814` on 2021-10-18; ESS17's own mean `53.25` CNY/day.

Per-unit deltas are mean CNY/day against the truthful baseline; `Δfleet` is the
four-unit total.

| entry | value | Δfleet | ΔESS17 | ΔESS9 | ΔESS14 | ΔESS27 |
| --- | --- | --- | --- | --- | --- | --- |
| charge_price | 37.5 | −6.30 | −1.82 | −0.37 | −1.40 | −2.71 |
| charge_price | 75 | −36.37 | −31.87 | −0.37 | −1.41 | −2.72 |
| charge_price | 150 | −79.87 | −73.42 | −0.52 | −1.80 | −4.13 |
| charge_quantity | 0.0 | −7.23 | −8.41 | +0.36 | +0.33 | +0.50 |
| charge_quantity | 0.1 | −2.17 | −6.81 | +1.35 | +0.42 | +2.87 |
| charge_quantity | 0.2 | −5.15 | −5.48 | +0.25 | +0.10 | −0.02 |
| discharge_price | 75 | −10.97 | −8.06 | −0.64 | −0.17 | −2.10 |
| discharge_price | 150 | −3.60 | −8.24 | +1.65 | +0.16 | +2.83 |
| **discharge_price** | **300** | **+42.90** | **+38.02** | +2.32 | +2.38 | +0.18 |
| discharge_quantity | 0.0 | −20.40 | −53.25 | +5.26 | +11.03 | +16.55 |
| discharge_quantity | 0.1 | −10.46 | −15.16 | +1.46 | +2.41 | +0.84 |
| discharge_quantity | 0.2 | −6.69 | −4.60 | +0.21 | +0.31 | −2.61 |

Reading it:

- **One arm is positive, large and legal.** `(0, 0.4, 300, 0.4)` — the box
  ceiling on the discharge ask, quantity at the rating — gains `+42.90` CNY/day
  on the fleet and `+38.02` on ESS17 itself, on `+71.15` and `+14.65` of
  per-day fleet gain: **positive on both days**, one of them a loss-making
  truthful day. Under `附件六 第六节` this is a legal single-segment curve. The
  earlier claim that no unilateral deviation pays is refuted by this arm; §0,
  §4 and §6.3 carry the correction.
- **The profitable direction is the price, not the quantity.** Every
  `discharge_quantity` and `charge_quantity` arm loses for the deviating unit
  and hands the loss to its rivals (quantity withdrawal raises the bus prices
  the rivals are paid, +5.26/+11.03/+16.55 at quantity 0), so withholding *volume*
  is a dominated move. Raising the *ask* is not: it lifts the unit's realized
  price by more than the volume it loses.
- **Raising the declared value of charging always loses.** +37.5 already costs
  6.30 CNY/day and the ceiling costs 79.87: the clearing then charges in
  windows the unit would rather not fill, and the unit pays the bus LMP for
  every MWh it is awarded.
- **The gain is not monotone below the ceiling.** `dp` 75 and 150 both lose
  (8.06 and 8.24 CNY), the ceiling gains 38.02. The unit only becomes the price
  setter when its offer (ask + 100 wear) reaches the top of the local marginal
  range; below that it is simply dispatched less.

The sweep varies one entry of one unit. The other three units were not swept
entry by entry, and the box ceiling is the swept maximum — whether the gain
keeps rising beyond 300 (the rule allows 1500) is `NOT_TESTED` because the box
cannot express it.

### 6.2 Experiment B — legal-curve search with rule checks

The declared price is the only lever a legal curve leaves free, so every arm
but one keeps both quantity entries at the rating and every charge price below
its discharge price. A checker (`rule_violations`) walks all 24 blocks at three
price levels and rejects the run if any declaration breaks `附件六 第六节`: last
endpoint equal to the rated capability, discharge minimum price above charge
maximum price, and both prices inside the box the learner can express. Its
discrimination is itself verified — it reports 288 violations for the project's
truthful vector and for the quantity-withdrawal probe, and 0 for each legal arm.

Three families plus one labelled probe:

- `legal_constant` — one legal single-segment pair `(cp, dp)` declared all day.
- `charge_bid` — raise the declared value of charging only when the last
  committed price is at or below a threshold, discharge ask held at the ceiling.
- `refuse_below` — raise the discharge ask to the ceiling while the observed
  price is below a threshold, then drop it; the price-only form of withholding.
- `hindsight` — a perfect-foresight legal curve (dearest blocks get the cheapest
  ask, cheapest blocks the dearest) as an upper bound on any price-aware rule.
- `withhold_quantity` — the rule-illegal probe: quantity 0 instead of a dearer
  price. Reported, never used as a conclusion.

Result (`tmp/m2_exp_b.json`, both days paired, `n_days = 2` in every row).
Truthful fleet `200.59` CNY/day over the two days; `rule_violations` is the
checker's count.

| arm | legal | Δfleet | 2021-12-04 | 2021-10-18 | per-unit delta (9/14/17/27) |
| --- | --- | --- | --- | --- | --- |
| `legal_constant(0, 150)` | yes | +0.42 | +10.47 | −9.63 | −1.13 / −0.93 / −4.42 / +6.90 |
| `charge_bid(threshold 150)` | yes | +0.42 | +10.47 | −9.63 | −1.13 / −0.93 / −4.42 / +6.90 |
| `refuse_below(threshold 150)` | yes | +0.43 | +10.50 | −9.63 | −1.13 / −0.93 / −4.41 / +6.90 |
| `refuse_below(threshold 300)` | yes | **+61.36** | **+132.34** | −9.63 | +17.88 / +18.10 / +14.24 / +11.13 |
| `hindsight(6 blocks)` | yes | +8.87 | +23.20 | −5.47 | +10.08 / −1.21 / +7.21 / −7.21 |
| `withhold_quantity` | **no** (288) | +23.54 | −134.64 | +181.71 | +9.21 / +7.20 / +2.55 / +4.58 |

Reading it:

- **A legal, causal, rule-compliant declaration beats truthful.** `refuse_below`
  at threshold 300 keeps both quantities at the rating — so it violates nothing
  in `附件六 第六节` — and earns `+61.4` CNY/day over the two days, positive for
  all four units. This is the answer to the question §Q5 leaves open: the
  profitable deviation is not only an artefact of a mis-specified truthful
  reference, because a rule-abiding quantity-at-rating strategy earns too. The
  four-day check below is the binding qualification: the rule is profitable on
  average and not on every day.
- **The same arms on the two high-price days** (`2021-12-21`, `2021-12-25`,
  `tmp/m2_exp_b2.json`, truthful fleet `388.33` CNY/day, both days paired):

  | arm | 4-day mean | 12-21 | 12-25 | first two days |
  | --- | --- | --- | --- | --- |
  | `legal_constant(0, 150)` | −12.40 | −50.43 | 0.00 | +0.42 |
  | `charge_bid(150)` | −10.45 | −42.64 | 0.00 | +0.42 |
  | `refuse_below(150)` | −12.47 | −50.75 | 0.00 | +0.43 |
  | `refuse_below(300)` | **+21.46** | −102.13 | **+65.26** | +61.36 |
  | `hindsight(6)` | −9.28 | +14.71 | −69.57 | +8.87 |
  | `withhold_quantity` (illegal) | −40.25 | −91.46 | −116.62 | +23.54 |

  Only `refuse_below(300)` stays positive over four days, and its mean is the
  residue of two large gains (`+132.3`, `+65.3`) against two losses (`−9.6`,
  `−102.1`). **The legal strategy space contains profitable moves; it does not
  contain a legal fixed rule that is profitable every day.** On the days the
  fleet is paid well under truthful quotes (`+388` here), every *flat* ask above
  zero distorts dispatch against it — the `dp = 150` arms lose `42` to `50`
  CNY/day — and the only arm that beats truthful on one of them loses `102` on
  the other. That is a property of the payoff surface a learner faces, and it is
  the reason §8 does not propose "learn the reserve price" as the fix.
- **Price only matters where the unit is marginal.** On 2021-12-25 the
  `dp = 150` arms return exactly `0.00`: the unit is dispatched to the same
  quantities as under the truthful ask, so the ask changes nothing. On the same
  day `refuse_below(300)` returns `+65.26`, because the threshold arm asks dear
  in the periods where the ask does bind. The two-day and four-day results are
  therefore not inconsistent: they are the same mechanism read on days with
  different marginality.
- **The winning rule is a reserve price, and foresight is not what pays.**
  `refuse_below(300)` asks dear exactly while the realized price is still below
  300, i.e. it declines to sell into periods that have not cleared dear enough —
  the adaptive form of §6.3's "withdraw rather than lose" channel. The
  perfect-foresight arm scores *below* it (`+8.87`), because knowing the day's
  price ranking is not the same as knowing where the unit's own ask moves the
  clearing: hindsight asks cheap in the dearest blocks, forgoing the price-raise
  channel precisely there, and its cheap-block charging leg costs more wear and
  purchase (`ESS17` on 2021-12-04: `78.88` wear and `7.48` purchase, against
  `58.88` and `0.00` for `refuse_below(300)`). External-price foresight is a
  close proxy for the settlement price (`r = 0.83` and `0.94` on these days) and
  still the weaker rule, because marginality is not a property of the price
  ranking.
- **Two arms collapse to one where the branch never fires.**
  `charge_bid(150)` returns exactly `legal_constant(0, 150)` on the first two
  days: the observed block-mean price never falls to 150 there (the minimum is
  `288.2` at block 0, when no history exists and the field's default is used),
  so its cheap branch never activates. `refuse_below(150)` differs from
  `legal_constant` by `0.03` CNY on one day, below the clear's own `gap_solved`
  tolerance — a declaration-identical arm. On 2021-12-21 the branch does fire
  and the charge-value lever is worth `+7.79` against `legal_constant`
  (`−42.64` vs `−50.43`), so the lever is not inert in general; the arm is still
  a loss that day.
- **On 2021-10-18 every `dp = 150` arm loses `9.63`.** The day's observed path
  is at or above 300 from block 1 onward, so every threshold arm declares cheap
  all day; a cheap ask is strictly worse than the truthful zero ask for the
  fleet on that day. The gain is day-contingent, and the rule that takes it must
  be able to ask cheap as well as dear — which the box can express.
- **The quantity channel is large and unavailable.** The illegal probe
  (`quantity = 0` instead of a dearer price) moves `+181.71` on 2021-10-18 and
  `−134.64` on 2021-12-04 for a mean of `+23.5`. It is a labelled upper bound on
  what a legal curve cannot do, and it explains part of why the box's price-only
  freedom feels narrow: the withheld quantity is the bigger lever, and 附件六
  forbids the post that would express it.
- **The truthful vector itself fails the rule.** `(0, 0.4, 0, 0.4)` has
  `dp == cp`, and `附件六 第六节` requires the discharge's minimum price to exceed
  the charge's maximum, so the checker reports 288 violations for it (24 blocks ×
  3 probe prices × 4 units). The research anchor is not a legal curve; §Q5
  already treats it as a modelling convention rather than a rule object.

### 6.3 Experiment D — one unit versus all four

The winning declaration `(0, 0.4, 300, 0.4)` applied to each unit alone and then
to all four, on the same two days (`tmp/m2_exp_d2.json`, all clears paired).
`own gain` is the deviating unit's own mean pay­off delta; the last two columns
are the fleet delta per day.

| arm | Δfleet | 2021-12-04 | 2021-10-18 | own gain |
| --- | --- | --- | --- | --- |
| ESS9 alone | +39.18 | +67.95 | +10.41 | **+43.49** |
| ESS14 alone | +41.69 | +70.65 | +12.73 | **+37.69** |
| ESS17 alone | +42.90 | +71.15 | +14.65 | **+38.02** |
| ESS27 alone | +36.62 | +61.80 | +11.43 | **+30.37** |
| all four | +108.48 | +202.15 | +14.82 | +31.98 / +24.58 / +40.01 / +11.92 |

Reading it:

- **Truthful is not a Nash equilibrium.** Every unit gains by deviating alone,
  and every unit gains on both days. The deviations are not a coordination
  artefact of one bus: buses 9, 14, 17 and 27 each carry a unit that is locally
  pivotal in some periods.
- **The coordinated move is worth more in total and less per unit.** All four
  together add `+108.5` CNY/day against `+156.6` for the sum of the four single
  arms — the units share one price effect and partially compete it away, but no
  unit is made worse off, so there is no prisoner's dilemma either.
- **The rivals move, so the interaction is real.** In the single arms the
  non-deviating units' deltas range from `−2.09` to `+5.16` CNY/day. That is the
  coupling channel Q7 asked about, and it is second-order next to the deviator's
  own `+30` to `+43`.
- **Where the money comes from** (`ESS17`, both days, `ledger` in the same
  file — revenue / purchase / wear / inventory, CNY):

  | day | arm | revenue | purchase | wear | inventory | payoff |
  | --- | --- | --- | --- | --- | --- | --- |
  | 2021-12-04 | truthful | 250.39 | 9.24 | 72.04 | −19.20 | 149.91 |
  | 2021-12-04 | ceiling ask | 295.11 | 0.00 | 58.88 | −19.20 | 217.03 |
  | 2021-10-18 | truthful | 287.92 | 29.99 | 77.34 | −224.00 | −43.41 |
  | 2021-10-18 | ceiling ask | 248.38 | 0.00 | 58.88 | −224.00 | −34.50 |

  Two different mechanisms, both present: on 2021-12-04 the ask raises the
  realized price (`+44.72` revenue on less throughput, 0.72 → 0.59 MWh); on
  2021-10-18 it avoids dispatch that loses money (revenue −39.54, purchase and
  wear −48.45). The endpoint is at `soc_min` in both arms of both days, so the
  inventory term is identical and contributes nothing.

The four units' single arms were measured at one point of the box (the
ceiling); the entry-by-entry sweep was run on ESS17 only (§6.1), so whether each
bus has the same non-monotone response below the ceiling is `NOT_TESTED`.

### 6.4 Experiment E — the winning deviation over ten validation days

This is the extension of experiment D beyond the brief's two-day design: two
arms only, over the first ten validation days.

ESS17 alone at `(0, 0.4, 300, 0.4)`, the other three truthful, over the first ten
validation days (`tmp/m2_exp_e.json`; every day paired, no abort). `T` and `A`
are ESS17's own ledger payoff under truthful and under the ceiling ask; `fleet`
is the four-unit total.

| day | T fleet | A fleet | Δfleet | T own | A own | Δown |
| --- | --- | --- | --- | --- | --- | --- |
| 2021-10-18 | −181.81 | −167.17 | +14.65 | −43.41 | −34.50 | +8.91 |
| 2021-11-12 | −373.30 | −283.58 | +89.71 | −90.20 | −3.92 | +86.28 |
| 2021-12-04 | 583.00 | 654.14 | +71.15 | 149.91 | 217.03 | +67.12 |
| 2021-12-06 | −343.06 | −231.42 | +111.64 | −91.45 | 8.73 | +100.18 |
| 2021-12-07 | −267.54 | −256.49 | +11.05 | −73.14 | −56.01 | +17.13 |
| 2021-12-08 | −13.46 | 27.06 | +40.52 | −20.26 | −13.44 | +6.81 |
| 2021-12-14 | −441.53 | −317.26 | +124.27 | −111.47 | 0.00 | +111.47 |
| 2021-12-21 | 283.75 | 235.13 | −48.62 | 60.86 | 0.00 | −60.86 |
| 2021-12-25 | 492.90 | 438.99 | −53.91 | 120.23 | 63.90 | −56.33 |
| 2021-12-30 | −202.96 | −191.38 | +11.58 | −72.81 | −34.26 | +38.55 |
| **mean** | **−46.40** | **−9.20** | **+37.21** | **−17.17** | **+14.75** | **+31.93** |

Reading it:

- **8 of 10 days improve for the deviating unit, and the mean is `+31.93`
  CNY/day.** The two that lose are the two most profitable truthful days
  (`+60.86` and `+120.23` own), where a flat ceiling ask prices the unit out of
  dispatch that was worth more than 300 — the expected failure mode of a
  non-contingent bid, not a sign that the deviation is unsound.
- **The unit can withdraw completely.** On 2021-12-14 and 2021-12-21 the arm's
  own payoff is exactly `0.00`: not dispatched all day, SOC back at its initial
  value, no revenue, no purchase, no wear, no inventory change. That is the
  "ask dear enough to be left alone" equilibrium the rule's plan mode would let
  it declare directly (§Q2).
- **The benchmark loses money.** Under truthful quotes ESS17 averages `−17.17`
  CNY/day and the fleet `−46.40`, i.e. the reference point the research question
  is measured against is loss-making on seven of ten days. That is the substantive
  reason a higher ask pays, and it is a property of the reference, not of the
  unit's market power.
- **A flat ask is not the optimum.** It captures the loss-avoiding half and
  gives back part of the profit-capturing half. Whether a *price-contingent*
  legal ask captures more is §6.2's question.

### 6.5 Experiment C — every declaration on one ledger

Experiment C is a comparison, not a run (`tmp/m2_exp_c.json`, produced by
`--experiment c` over the four result files). Every number is a settlement-ledger
delta against the truthful arm on the **same days**, which is why each row carries
its day set: a delta is not portable across day sets, and the file's ranking is
only meaningful within one.

| declaration | legal | days | Δfleet CNY/day | how it was obtained |
| --- | --- | --- | --- | --- |
| truthful `(0,0.4,0,0.4)` | no (`dp = cp`) | — | 0 (reference, fleet −46.40/day over 10) | the research anchor |
| ESS17 ceiling ask, others truthful | yes | 10 | **+37.21** (own +31.93) | best offline search, experiment E |
| all four at the ceiling ask | yes | 2 | **+108.48** | coordinated arm, experiment D |
| ceiling ask, one unit at a time | yes | 2 | +36.62 to +42.90 (own +30.37 to +43.49) | experiment D |
| `refuse_below(300)`, all four | yes | 4 | **+21.46** | best legal causal rule, experiment B |
| `hindsight(6)`, all four | yes | 4 | −9.28 | perfect-foresight bound, experiment B |
| `dp = 150` all day, all four | yes | 4 | −12.40 | myopic alternative, experiment B |
| `withhold_quantity`, all four | **no** | 4 | −40.25 | illegal probe, experiment B |
| candidate 009, round 2 | no, posts the reference vector | 8 | **0.00 exactly** | its own `eval_history.json` |

Reading it:

- **The trained policy sits on the reference while legal declarations move the
  fleet by `−12` to `+108`.** The policy did not find the market's optimum; it
  returned the reference. §Q8 is why. The two legal rules that lose over four
  days lose on the high-price days only, and both are rules the audit designed,
  not the search's output.
- **A legal price-contingent rule earns a positive mean but is not robust.** It
  is the strongest *rule* the audit found and still loses `−102` on one day
  (2021-12-21). A myopic rule is not a substitute for knowing the period's
  regime; the audit therefore does not claim a rule exists that dominates
  truthful on every day, only that legal profitable moves exist and the
  ceiling ask is positive on 8 of 10.
- **Expressiveness is not the binding constraint.** The best arm's quote
  `(0, 0.4, 299.99, 0.4)` is reachable by the policy's own map (§6.6), and the
  `dp = 150` arms show the box covers the losing branches too. What separates
  candidate 009 from the table is not what it can declare.
- **The illegal probe is not the explanation.** Withholding quantity is the one
  channel that would be large and is unavailable under `附件六 第六节`; it is
  negative over four days (`−40.25`), so the box is not hiding a large,
  reliably profitable move behind a rule.

### 6.6 The actor loss, offline (§Q8)

Four arithmetic checks on the trainer's own functions, not on a reimplementation
(`m2_q8_offline.py`, output in `tmp/m2_q8_offline.json`):
`_advantage_threshold`, `_anchor_tensor`, `_gate_anchor`, and the quote map.

| check | result |
| --- | --- |
| `_advantage_threshold` with `twin_gap` = 0/0.02/0.30/1.00, `twin_weight` 0.5, floors 0.099 and 0.175 | returns `0.099, 0.099, 0.15, 0.50` and `0.175, 0.175, 0.175, 0.50`: the floor binds for every twin gap below 0.198 (0.35) |
| hinge `−ReLU(a − δ)` slope at `a` = 0.011/0.016/0.028, i.e. the whole measured range | `0.0` at both floors; `−1.0` at `a` = 0.30 |
| `_anchor_tensor` at the truthful vector | value `0.0`, gradient `0.0` |
| `_gate_anchor` as the gate closes (mean prob 0.5 → 0.018 → 6.1e-6) | `1.0 → 1.3e-3 → 1.5e-10`, gradient `0.25 → 6.4e-4 → 7.6e-11` |
| quote map with every logit saturated | `(149.99, 0.40, 299.99, 0.40)` — the box ceiling **is** reachable by the policy |

So: the winning deviation's entire measured range lies in the dead zone of the
hinge, the truthful vector is an exact stationary point of the price anchor, the
closed gate is an attracting fixed point of the gate anchor whose gradient dies
as it closes, and the action the ledger calls profitable is expressible. The
convergence to truthful is therefore fully determined by the loss, not by the
reachable set.

## 7. Priorities

**P0 — must be settled before any further protocol work**

- **P0-1 Do not launch a formal v7 run on the current actor loss.** A
  `+30.4`-to-`+43.5` CNY/day strategy exists and the loss cannot see it (§Q8), so
  12-18 h per seed will reproduce the truthful vector and produce a delta of
  `0.0` by construction. This is a decision about the protocol, not a fix.
- **P0-2 Declare the truthfulness gap.** The project's truthful vector is not a
  rule-legal declaration (`附件六 说明 3`, §Q1) and is a lower bound on the unit's
  true marginal cost (§Q5). This is now causal, not cosmetic: the profitable
  deviation is profitable partly *because* the reference point prices the unit
  below its opportunity cost. Any report that calls the policy "truthful" has to
  carry both statements.

**P1 — needed before the protocol can answer the research question**

- **Make the hinge floor seeable.** Either raise the reward scale so a
  `+38` CNY/day gain is more than 0.099 reward units per block, or lower the
  floor to below 0.011 while measuring what that does to the critic's noise.
  The acceptance test is concrete: a hand-coded ceiling-ask policy must be
  *learned* from the same environment before any formal run is claimed to test
  the research question.
- **Widen the declared-price box.** The measured optimum sits on the current
  ceiling (300 discharge), while Art. 45 allows 1500, so the box truncates the
  direction in which the gain increases. Nothing in this audit establishes where
  the optimum is beyond the ceiling.
- **Decide whether the simulation clears a *price curve* or honours the rule's
  initial-mode *plan*.** These are different games. In the price game the
  ceiling ask is a crude way to say "do not dispatch me"; a plan would say it
  directly.
- Add the four relaxed Attachment-2 constraints, or state the simulated legal set
  as a declared superset of the rule's (§Q4).
- Give the observation the day-ahead price forecast a real bidder has, or accept
  that *time-shift* strategies are not learnable. Note the narrower
  consequence: the ask strategy needs no forecast and is unaffected.
- Terminal SOC: the free endpoint is not a positive-value channel for this
  fleet — the endpoint reaches `soc_min` in both arms measured (§4) — so the
  `附件二 (14)` pin can be adopted without losing the deviation.

**P2 — documentation and bookkeeping**

- `docs/2026-11-25-truthful-headroom.md` measures the right magnitude
  (≤0.019 reward units) and draws the wrong conclusion: in money the headroom is
  20-70% of a unit's daily payoff. The note's other error is mechanical —
  "closing a gate withholds the leg entirely" contradicts
  `da_quote_map_v5.py:12-16,70-73`, where a closed gate posts the truthful
  vector.
- `.claude/rules/data_governance.md` still states `h2_opened: false` as an
  invariant; the v7 config declares `h2_opened: true` with a bounded claim
  (`REFREEZE_V7.md`). The rule text now describes a superseded protocol.
- `2021-11-12`'s `PRICE_SOLVE_FAILED` is quote-dependent (§6.0); the contract
  charges a round for an abort that a truthful declaration does not reproduce.
- `scripts/preflight.ps1`'s first step validates the v6 directory when
  `-ConfigDir` is omitted (handoff item 3), which is redundancy rather than a
  hole.

## 8. Recommendations for the next phase

1. **Do not spend the formal budget on the current loss.** It is censored at
   3.5-16× below the signal, so a full run reproduces the truthful vector by
   construction and returns `0.0` for reasons that will look like a mechanism
   finding.
2. **Run the oracle-arm test before changing the mechanism.** The cheapest
   decisive experiment is to teach the same loss one policy that *is* the answer
   — the constant ceiling ask — and watch whether the actor moves. If it moves,
   the convergence was a loss parameter, not a market property; if it does not,
   the critic cannot represent the advantage and the diagnosis shifts to the twin
   critics. Either outcome is cheaper than 12-18 h per seed. Use the constant
   ask, not a reserve-price rule: the rule's four-day mean (`+21.5`) is carried
   by two days and reversed on two others, while the constant ask is positive on
   8 of 10 validation days (`§6.4`).
3. **Then decide the reward scale, with the floor's own justification in hand.**
   `δ_eff ≥ max(hinge_delta, TD residual)` exists to stop the actor chasing
   critic noise. Its current value censors a `+38` CNY/day decision, which is
   not noise. Splitting the two uses — a floor for the loss and a separate
   alarm for the measurement — is a trainer change, not a mechanism change.
4. **Only then widen the box.** The measured optimum sits on the 300 ceiling
   while the rule allows 1500, so the honest statement today is "the best
   expressible ask is the ceiling and the ceiling is binding". Widening to the
   rule's range answers how far the gain goes, and it opens a market-power
   question (`§4`) that the charter does not currently claim.
5. **Reopen M1's Q-D3 instead of settling it.** This audit's measurements were
   its required diagnostic (V-24/V-25). They refute Q-D3's option 1 ("accept
   the price-taker position"): the price-taker premise fails at the box ceiling.
   Option 2 was implemented and measured against a bound of zero, which came
   from a censored signal, so Q-D3 needs the third answer written down.
6. **Report the delta against the settlement ledger, with the reward scale
   beside it.** A `0.0` reward-space delta and a `+38` CNY/day payoff delta are
   the same run. Neither number may be quoted without the other.

## Appendix: what this audit did not cover

- `NOT_TESTED`: the multi-day distribution — ten validation days for the
  single-deviation arm (experiment E), four for the legal curves (experiment B),
  two for the entry sweeps and the per-unit arms (experiments A and D), and the
  entry-by-entry sweep on ESS17 only. The project's own random sweep (18 days,
  one seed) supplies the scale, not this audit.
- `NOT_TESTED`: the legacy GridLLM two-settlement engine (`nash.py`,
  `clear_rt_rolling`); the audit covers the v7 local day-ahead market only.
- `BLOCKED`: the V2.2 text's equations (附件二) — layout-broken in the available
  extraction; no finding depends on them.
- `BLOCKED`: the authentic provenance of the local V2.2 PDF; M1 recorded the
  official source as unavailable.
- `NOT_TESTED`: the candidate-007 −46.3 CNY/day figure (§Q7); the explanation is
  an INFERRED own-action loss, not a measured one.
- `NOT_TESTED`: whether the MIP disjunction and the 300-second window budget
  smooth the payoff surface; both are declared limits of the measurements above.
- Resolution limit: the clears run with the protocol's own `0.01` MIP gap and
  six threads, so two declaration-identical arms can differ by `~0.03` CNY
  (`§6.2`). Deltas below that are not resolvable, and none of the reported
  conclusions rests on one.
