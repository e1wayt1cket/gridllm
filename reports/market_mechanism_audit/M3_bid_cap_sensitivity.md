# M3: bid-cap sensitivity of the storage quote action space

Date: 2026-11-25. Audit scope: the discharge and charge quote upper bounds the
learner carries, against the Jiangsu day-ahead declaration band, and what a
wider bound would be worth and cost.

Nothing frozen was edited, no formal training was launched, and every
measurement below comes from offline clearing on days that already exist in the
validation block. The prototype scripts are in
`reports/market_mechanism_audit/M3_bid_cap_sensitivity_2026-11-25/prototype/`.

Verdict vocabulary follows `.claude/rules/reporting.md`: `PASS` (measured),
`FAIL` (measured contradiction), `INFERRED` (derived, source named),
`NOT_TESTED`, `BLOCKED`.

## 0. Answers

| # | Question | Answer | Status |
| --- | --- | --- | --- |
| 1 | Is 300 the real hard cap on the discharge ask? | Yes, for the learner. Four layers exist (map asymptote, action spec, clearing band, rule band); the effective one is 300, and it is *two* independent literals plus a clip that sits after the map. The clearing's own band is 600 and the rule's is 1500. | PASS |
| 2 | What do the V2.2 clauses say, and is the band daily? | Declaration band `[0, 1500]` (Art 45, now read from the V2.2 primary text). The *day's* band is a D-1 09:30 published boundary condition (Art 41(6)) and is adjusted dynamically (Art 176); the operating-parameter annex fixes the *nodal settlement* price at 200–1500 and a secondary limit at 234.6–547.4. Both curves of a storage unit share the declaration band. | PASS |
| 3 | Six cap experiments | Six caps 300/400/600/900/1200/1500 cleared on a fixed four-day set, and 300/400/600/1500 extended to the full ten-day validation block. | PASS |
| 4 | Cleared quantity, nodal price, settlement revenue | On ten days 400 beats 300 by +13.76 CNY/day of ESS17 payoff (+21.56 fleet), with less volume (1.58 vs 3.58 MWh) — the gain comes from declining loss-making sales and from a higher price on the ones kept. From 611 up nothing trades at all: the arm is a total withdrawal earning exactly 0.00, and 600 vs 1500 differ by 0.27 CNY/day over ten days. | PASS |
| 5 | Gradient saturation / resolution / utilisation | No saturation today (the trained actor sits at the truthful vector, so box utilisation is 0). If the cap rises alone, per-logit resolution scales with it: 58.8 → 294 CNY/logit, exploration step 29.4 → 147 CNY per σ. Levels over the reachable band stay at 10.1 up to cap 600 (but that band only reaches 594), then fall to 4.8 at 1500, where just over half the core sits above any price the market pays; the deviation regulariser's units weaken 25×. | PASS |
| 6 | Does widening need a new parameterisation? | Yes. The cap is not a clamp value; it is simultaneously the map's price scale, the exploration sampler's scale, the deviation penalty's normaliser and the env's clip bound. Four call sites, two of them frozen literals. Moving one is a silent clip, not a widening. | PASS |
| 7 | Must both legs be extended? | No. Both legs share the rule's `[0, 1500]`, but the charge leg's profitable direction is *downward* and its floor is already 0; every measured upward move loses money, and the rule's own `min(discharge) > max(charge)` ordering is what couples the two. Keep the charge cap at 150 and record it as a deliberate narrowing. | PASS; the one untested pairing is listed in §10.2 |
| 8 | 4-dim action vs the rule's ≤10 segments | A 0.4 MW unit can declare at most **four** segments (0.1 MW minimum step, last endpoint at rated), so N≤10 never binds. The gap is elsewhere: our clearing takes one price and one quantity per period and has no segment structure at all, and it re-quotes every block while a real storage declaration is fixed for the whole day. | PASS |

The single most consequential finding is that the ask's ceiling is also the
unit's **refusal switch**. The action box has no price below which the unit
declines to sell, so the only way to say "not at this price" is to ask above the
day's clearing price — and the day's ceiling (the storage-bus price maximum
minus wear) runs from 209 to 611 CNY/MWh across the ten validation days. A box
that stops at 300 makes refusal inexpressible on the days whose ceiling falls
between 300 and 400, and §4.3 measures the cost: on two days the unit is forced
into sales that cost it 34–56 CNY/day. On the ten-day block the best constant
of the six is 400, worth +13.76 CNY/day of ESS17 payoff over the current 300,
and everything from ~611 up is indistinguishable from a total withdrawal. §9
states what follows for V8 only after §1 and §2 are settled.

## 1. Three caps, and one of them is two literals

A discharge ask is bounded three times before it reaches the solver, and a
fourth time by the rule.

1. **The quote map.** `da_quote_map_v5.ACTION_BOX_HIGH` is
   `(150.0, 0.4, 300.0, 0.4)`; `forward_policy_v5` computes
   `discharge_price = gate[1] * ACTION_BOX_HIGH[2] * g(z)` where `g` is
   `da_quote_map`'s linear-core/quadratic-tail map. `g` is bounded above by 1
   and approaches it asymptotically — 0.99 at the core's edge `z = 2.5`
   (297.0 CNY), 0.99971 at `z = 3` (299.91), 0.99996 at `z = 4` (299.99) — so
   through the map the ask never reaches 300 exactly and can never exceed it.
2. **The action spec.** `rl_spec_v7.ACTION_STORAGE_QUOTE_V5.bounds` declares
   `discharge_price: (0.0, 300.0)` and `charge_price: (0.0, 150.0)` as its own
   literals. It does **not** read `ACTION_BOX_HIGH`. `rl_da_env.step` projects
   each action with `np.clip(act[i], *spec.bounds[name])` *after* the map.
3. **The clearing's research interval.** `local_da_days.window_day` passes
   positional `0., 600.` into `DayAheadInput.bid_price_lower/upper`;
   `local_da_contracts.validate_day` raises
   `"Bid price is outside the declared research interval"` for any quote
   outside that interval. This is validation only — nothing clamps the cleared
   price, which comes from the balance dual.
4. **The rule.** `[0, 1500]` (V2.2 Art 45), published per day (Art 41(6)).

So 300 is the real cap for the learner, and it is enforced by two literals that
must move together. Raising only the map constant leaves `rl_da_env`'s clip
flattening every ask above 300 to exactly 300 — a flat region whose gradient is
zero, which is worse than the current bound because the actor would be
punished for reaching *up* with no signal at all. Raising only the spec bound
changes nothing, because the map cannot compute a value above 297 in its core.
And any quote above 600 fails validation before the solve, so a 1500 declaration
needs that third constant moved as well.

`docs/2026-11-25-v7-handoff.md` and the M1 traceability sheet already record
that the action box is unrelated to the rule (`R-45`: "现行动作箱 0-150/0-300
与规则无关"). §1 confirms that read and adds the two-literal and post-map-clip
detail.

## 2. The rule clauses, and what the market actually publishes

Sources: `output/text/jiangsu_spot_market_rules_v2_2.txt`, the V2.2 rule text
with its 苏发改能源函〔2025〕407号 covering letter (in force from 2026-01-01) and
the 运行参数建议值 annex approved by the market management committee on
2025-12-12. The extraction note at the head of that file states that the first
two pages were transcribed from page images, that formulas and complex tables
may be incomplete, and that no internal inconsistency was rewritten; the
citations below are line-anchored in that extraction.

### 2.1 Declaration band and its daily publication

- **Art 45** (line 651): `电能量申报价格上限 1500 元/兆瓦时，下限 0 元/兆瓦时`.
  A flat, stated number for energy declarations.
- **Art 41(6)** (lines 623–624): D-1 09:30 the operator publishes, among the
  boundary conditions, `D 日市场电能量申报价格上下限、电能量结算价格上下限情况
  （公开信息）` — the *day's* band is a published parameter, not the constant.
- **Art 176** (lines 1962–1966): the operator sets the declaration and
  settlement bands and `根据市场建设情况，动态调整…上下限`.
- **Art 177** (lines 1967–1985): three initial risk controls — nodal settlement
  price limits, a secondary settlement-price limit, and a quote-behaviour test
  for generators with `α ∈ [1, 1.5]` over `(60%, 100%]` output segments.

### 2.2 The annex's numbers

`江苏省电力现货市场运行参数建议值` (from line 4934, PDF page 140):

| item | parameter | value |
| --- | --- | --- |
| 6 | 节点结算（日前或实时）分时价格上下限 | **200–1500 CNY/MWh** |
| 7 | 结算二级价格限值 | **234.6–547.4 CNY/MWh** |
| 8 | 发电机组报价行为测试比值系数 α | 1.3 |

Two consequences matter here and neither is implemented in our clearing:

- The **settlement** nodal price is limited to 200–1500. The declaration floor
  is 0, so a unit may declare 0 and still be paid at least 200 — a floor our
  clearing does not carry. On 2021-12-21 the storage-bus daily mean is 202.2
  CNY/MWh, so individual period prices sit close to, and probably below, the
  floor; the per-period minimum was not recorded (`NOT_TESTED`).
- The **secondary** limit clamps the unified settlement point's 96-point mean
  into 234.6–547.4, replacing extremes by the next order statistic when the
  mean falls outside. 2021-12-21's storage-bus mean of 202.2 is below that
  floor, i.e. inside the region where the real rule would lift it. Our clearing
  implements neither limit, so a withholding strategy here faces a lower price
  on low-price days than the real rule would deliver.

Whether either limit changes the *ranking* of ask levels is not measured
(`NOT_TESTED`); what is measured is that one of the ten validation days clears
below the rule's secondary floor.

### 2.3 Storage curves

- **Art 54** (lines 751–761): grid-side storage declares by station, a D-day
  charge price-quantity curve and a discharge price-quantity curve; first
  segment starts at 0, its endpoint is at least 25% of rated charge/discharge
  power, the last endpoint equals rated power, segments are contiguous, the
  curve is monotone non-decreasing with output, each step is at least 0.1 MW,
  and `每段报价均不可低于申报价格的下限值，不可高于申报价格的上限值`.
- **附件六 第六节 说明 1–6** (lines 4874–4889): first segment starts at 0; last
  endpoint equals maximum charge/discharge capability; each segment starts
  where the previous one ended; `随着出力增加，充电价格曲线应单调非递增，放电价格
  曲线应单调非递减，放电最低报价高于充电最高报价` (说明 3, lines 4878–4879);
  N≤10 (说明 4, line 4880); every segment inside the day's band (说明 5); both
  curves declared every day (说明 6, line 4889).

Two things the rule settles for us:

- **Both curves share the same band.** There is no storage-specific price band
  narrower or wider than Art 45's `[0, 1500]`; the annex only requires each
  segment to be inside it.
- **`min(discharge) > max(charge)`.** The ordering is a rule requirement, and
  the truthful vector `[0, 0.4, 0, 0.4]` violates it (`0 > 0` is false). M2
  counted 288 such violations per day against the probe grid; this audit did
  not add to that count, it only records that the ordering is what couples the
  two legs, which §7 uses.

### 2.4 An internal inconsistency in V2.2

Art 54 says both curves are `随出力增加单调非递减`. The annex's storage form
says the charge curve is `单调非递增`. The two statements contradict each other
for the charge leg. The annex is the declaration form actually submitted and is
storage-specific, so this audit reads the charge curve as non-increasing and
records the conflict rather than resolving it. It does not affect any
measurement below, because every arm here declares a single segment.

### 2.5 Rule to code

| rule | code | status |
| --- | --- | --- |
| Art 45, declaration band 0–1500 | box 0–150 / 0–300; clearing band 0–600 | **FAIL** — 5× narrower than the rule |
| Art 41(6), the day's band is published D-1 | band is a compile-time constant | **FAIL** — no daily band exists |
| Art 54, storage declares curves | one price and one quantity per period | **PARTIAL** — see §8 |
| 附件六 说明 3, `min(discharge) > max(charge)` | no ordering enforced | **FAIL** — truthful vector violates it |
| 附件六 说明 4, N≤10 | single segment | **PARTIAL**, and N≤10 is unreachable at 0.4 MW anyway |
| 附件六 说明 6, both curves daily | both legs every block | **PASS** |
| 运行参数 6, nodal settlement price 200–1500 | none | **FAIL** (not implemented; measured storage-bus maxima 309–712, daily means 202–414) |
| 运行参数 7, secondary limit 234.6–547.4 | none | **FAIL** (not implemented) |
| 运行参数 8, α = 1.3 quote-behaviour test | none | Rule names generators; storage not covered as written |

The rule-to-code mapping is complete for the price band. §9 therefore may
propose a change, which it does under the constraints stated there.

## 3. Experiment design

All arms run through the M2 window replica, which restates the v7 training
protocol's 24-block walk over the pinned clearing path
(`local_da_days.window_day`, `local_da_clearing.ClearingModel`,
`local_da_accounting.unit_cash`) and was verified against a recorded run to the
`G_b1` values in `eval_history.json`. The replica exists because the python that
carries Gurobi has no torch.

Held fixed across every arm on a given day: the load date, the price date, the
load and price curves, every other participant's quotes (truthful), the initial
SOC (0.5), the rolling horizon (20 periods), the commit size (4 periods), the
clearing options (`mip_gap = 0.01`, 300 s), and the terminal-SOC treatment
(carried, not pinned). The only thing that varies within a cap arm is the
deviating unit's declared discharge ask.

**The clearing band.** `window_day` declares `[0, 600]`, so a 900 or 1500 quote
would be rejected before the solve. Every arm — including the truthful one —
clears against `[0, 1500]` instead, by replacing the returned
`DayAheadInput.bid_price_upper`. The band is therefore constant across arms and
the only within-arm variable is the declared ask. This is a deliberate
departure from the production band, and it is the one configuration change the
experiment needs; §9 treats moving the production constant as a separate item.

Arms:

- `ess17_<cap>` — ESS17 declares `[0, 0.4, cap, 0.4]` in every block; the other
  three units stay truthful. This is the single-unit deviation.
- `all_<cap>` — every unit declares the same ask.
- `charge_<value>` — ESS17 declares `charge_price = value` and
  `discharge_price = 1500`, so only the charge leg can trade.
- `cp<value>_dp300` — ESS17 declares `charge_price = value` with the discharge
  ask held at 300, so the charge verdict is measured against an ask the ledger
  says is active.

Days: a four-day set (`2021-12-04`, `2021-10-18`, `2021-12-21`, `2021-12-25`)
carries all six caps; the ten-day validation block carries 300/400/600/1500.
The four-day set was chosen before any result and turned out to be a 2-wins
2-losses slice of a block that is 8 wins 2 losses, which is why §4.3 extends
the decisive caps to all ten days rather than reporting four-day means as if
they were block means.

Each day's reported payoff is `unit_cash`'s settlement ledger — revenue at the
unit's bus LMP, minus purchases, minus wear at 100 CNY/MWh, plus the day-end
inventory valued at the closing external price. It is the same object the
research KPIs read.

## 4. Results

### 4.1 The truthful day, and the ceiling ask it implies

Per-day truth arm, with ESS17's own payoff and the highest storage-bus LMP over
the committed periods:

| day | fleet payoff | ESS17 own | charge MWh | discharge MWh | mean LMP | max LMP |
| --- | --- | --- | --- | --- | --- | --- |
| 2021-12-04 | 583.00 | 149.91 | 0.071 | 0.649 | 368.6 | 621.2 |
| 2021-10-18 | −181.81 | −43.41 | 0.100 | 0.673 | 413.9 | 710.9 |
| 2021-12-21 | 283.75 | 60.86 | 0.432 | 0.954 | 202.2 | 309.0 |
| 2021-12-25 | 492.90 | 120.23 | 0.004 | 0.592 | 329.2 | 402.5 |

A withdrawal is worth exactly 0.00, so a unit with a truthful offer of
`ask + 100` stops trading once the ask exceeds the day's highest relevant bus
price minus wear. That ceiling is 209, 302, 521 and 611 CNY/MWh on these four
days. The box's 300 sits *inside* that range: it truncates the markup on the two
high-price days, is irrelevant on 2021-12-21 (where any ask above 209 already
withdraws), and is roughly at the boundary on 2021-12-25.

### 4.2 Six caps, one unit deviating

ESS17 declares `[0, 0.4, cap, 0.4]` every block, the other three units stay
truthful. Δfleet is the fleet payoff minus the truthful fleet payoff on the
same day; "own Δ" is the same difference for ESS17.

| cap | day | Δfleet | ESS17 own | own Δ | discharge MWh | mean LMP | max LMP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | 12-04 | +71.15 | 217.03 | +67.12 | 0.589 | 367.7 | 628.0 |
| 300 | 10-18 | +14.65 | −34.50 | +8.91 | 0.589 | 383.2 | 457.3 |
| 300 | 12-21 | −48.62 | 0.00 | −60.86 | 0.000 | 203.0 | 308.0 |
| 300 | 12-25 | −53.91 | 63.90 | −56.33 | 0.239 | 329.6 | 402.2 |
| 400 | 12-04 | +122.52 | 255.29 | +105.38 | 0.589 | 365.7 | 622.4 |
| 400 | 10-18 | +61.04 | 7.30 | +50.72 | 0.373 | 392.4 | 525.1 |
| 400 | 12-21 | −48.40 | 0.00 | −60.86 | 0.000 | 203.0 | 307.9 |
| 400 | 12-25 | −116.98 | 0.00 | −120.23 | 0.000 | 329.9 | 402.8 |
| 600 | 12-04 | −95.72 | 0.00 | −149.91 | 0.000 | 374.4 | 636.2 |
| 600 | 10-18 | +65.44 | 2.69 | +46.10 | 0.012 | 411.2 | 709.4 |
| 600 | 12-21 | −48.40 | 0.00 | −60.86 | 0.000 | 202.9 | 308.0 |
| 600 | 12-25 | −116.98 | 0.00 | −120.23 | 0.000 | 329.9 | 402.8 |
| 900 | 12-04 | −95.71 | 0.00 | −149.91 | 0.000 | 374.5 | 637.1 |
| 900 | 10-18 | +58.38 | 0.00 | +43.41 | 0.000 | 411.5 | 709.8 |
| 900 | 12-21 | −49.04 | 0.00 | −60.86 | 0.000 | 203.1 | 308.9 |
| 900 | 12-25 | −116.98 | 0.00 | −120.23 | 0.000 | 329.9 | 402.8 |
| 1200 | 12-04 | −97.07 | 0.00 | −149.91 | 0.000 | 372.6 | 618.5 |
| 1200 | 10-18 | +64.50 | 0.00 | +43.41 | 0.000 | 411.2 | 708.2 |
| 1200 | 12-21 | −48.97 | 0.00 | −60.86 | 0.000 | 203.0 | 308.8 |
| 1200 | 12-25 | −116.98 | 0.00 | −120.23 | 0.000 | 329.9 | 402.8 |
| 1500 | 12-04 | −95.79 | 0.00 | −149.91 | 0.000 | 374.3 | 625.7 |
| 1500 | 10-18 | +62.61 | 0.00 | +43.41 | 0.000 | 411.1 | 709.8 |
| 1500 | 12-21 | −48.63 | 0.00 | −60.86 | 0.000 | 202.9 | 308.1 |
| 1500 | 12-25 | −116.98 | 0.00 | −120.23 | 0.000 | 329.9 | 402.8 |

Four-day means: cap 300 gives Δfleet −4.18 and own Δ −10.29; 400 gives +4.54 and
−6.25; 600 −48.91 and −71.23; 900 −50.84 and −71.90; 1200 −49.63 and −71.90;
1500 −49.70 and −71.90.

Three readings:

- **Between 300 and 400 the gain is a price, not a quantity.** On 2021-12-04 the
  unit discharges 0.589 MWh at both caps and earns 38.26 CNY more; the fleet
  gains 51.37 more, i.e. the other three units also ride the higher clearing
  price. On 2021-10-18 it discharges *less* (0.373 vs 0.589) and still earns
  41.81 more. Nothing about the volume changed for the better; the ask did.
- **Above ~600 the cap is inert because the ask stops being a price and becomes
  a refusal.** Every cap from 600 to 1500 produces the same behaviour — no
  discharge, own payoff exactly 0.00 — and differences of 1–2 CNY between those
  rows are MIP tolerance, not response. The withdraw condition is
  `ask > day ceiling` with the ceilings of §4.1 (209/302/521/611), so the
  smallest constant ask that guarantees withdrawal on all four days is 611 and
  anything above it is behaviourally identical. The range from 611 to 1500 buys
  no expressible action.
- **The optimum is day-dependent and the box truncates on exactly the days it
  matters.** 400 is better than 300 by 38–42 CNY of own payoff (46–51 of fleet)
  on the two high-price days and worse by 64 on 2021-12-25, where an ask of 400
  crosses the day's ceiling and the unit withdraws. A single numeric cap cannot
  be optimal across days; what a wider cap buys is the *range*, not a better
  constant.

### 4.3 Ten-day comparison

The four-day set of §4.2 is 2 wins and 2 losses out of a block that is 8 and 2,
so it can only rank caps, not measure them. Every decisive cap is extended to
the full ten-day validation block here; the cap-300 arm is cleared on all ten
days by `m3_cap_sweep.py` and reproduces M2's experiment E to the cent on the
overlap (per-day own deltas 86.28/100.18/17.13/6.81/111.47/38.55 and the
four-day values, ten-day totals +31.93 own and +37.20 fleet).

| cap | own Δ (ESS17) | fleet Δ | mean own payoff | discharge MWh | charge MWh | mean committed LMP |
| --- | --- | --- | --- | --- | --- | --- |
| truthful | — | — | −17.17 | 7.631 | 2.059 | 320.8 |
| 300 | +31.93 | +37.20 | +14.75 | 3.584 | 0.000 | 316.3 |
| 400 | **+45.69** | **+58.76** | **+28.51** | 1.581 | 0.000 | 318.5 |
| 600 | +17.44 | +33.53 | +0.27 | 0.012 | 0.000 | 322.3 |
| 1500 | +17.17 | +35.47 | 0.00 | 0.000 | 0.000 | 322.2 |

Per-day own deltas, cap 300 against cap 400:

| day | 300 | 400 | difference |
| --- | --- | --- | --- |
| 10-18 | +8.9 | +50.7 | +41.8 |
| 11-12 | +86.3 | +89.5 | +3.2 |
| 12-04 | +67.1 | +105.4 | +38.3 |
| 12-06 | +100.2 | +114.7 | +14.5 |
| 12-07 | +17.1 | +73.1 | +56.0 |
| 12-08 | +6.8 | +20.3 | +13.4 |
| 12-14 | +111.5 | +111.5 | 0.0 |
| 12-21 | −60.9 | −60.9 | 0.0 |
| 12-25 | −56.3 | −120.2 | −63.9 |
| 12-30 | +38.6 | +72.8 | +34.3 |

Readings:

- **The ranking is 400 > 300 > 1500 ≈ 600.** The current box's 300 is not the
  best constant of the six; 400 is better on the block by 13.76 CNY/day of ESS17
  payoff and 21.56 of fleet payoff. The optimum was not *located* — no cap
  between 400 and 600 was run — so 400 is "best of six", not the argmax.
- **400 wins by refusing, not by selling.** Discharge falls from 3.58 MWh at 300
  to 1.58 at 400 while payoff rises, and the biggest single gains are on the two
  days where 300 still trades at a loss: 12-07 (own −56.01 at 300, exactly 0.00
  at 400) and 12-30 (−34.26 at 300, 0.00 at 400). At 300 the unit is *forced*
  into those sales; at 400 it declines them. That is the refusal switch, and it
  is the box's real cost.
- **The markup component is real but secondary.** On 12-04 and 12-06 the volume
  is unchanged (0.589 MWh) or lower and the revenue is higher — +38.3 and +14.5
  — which is a pure price effect, and 10-18 adds a third.
- **One day punishes a wide ask.** 12-25 has a 302 CNY ceiling and a 120 CNY
  truthful profit; at 400 the unit withdraws and gives all of it up (−63.9
  against 300). A constant 400 trades a 63.9 CNY loss on that day for 3–56 CNY
  gains on seven others.
- **Everything above 600 is the same arm.** 600, 1200 and 1500 differ only by MIP
  tolerance; 600 vs 1500 is 0.27 CNY/day over ten days. There is no measured
  payoff reason to go past ~611, the highest ceiling the measured bus maxima
  imply.
- **The positive means are not evidence of a better market.** Truthful loses on
  seven of the ten days (mean −17.17), so replacing a loss with 0.00 lifts the
  mean without any trade improving. That is M2's reading that truthful is not an
  equilibrium, restated in payoff terms, and it is why a policy that only learns
  "withdraw" would look good on this block and be worthless on a profitable one.
- **The optimum moves with the day.** The refusal threshold per day is bounded
  above by the storage-bus price maximum minus wear: 209, 296, 302, 302, 312,
  455, 503, 521, 553, 611 across the ten days. A policy that re-quotes every
  block can in principle track it; a single constant cannot. That is an argument
  for a box wide enough to contain the range, not for any particular value in
  it.

### 4.4 A fleet-wide ask

If every unit declares the same ask, the storage fleet stops selling as a
block:

| arm | 12-04 | 10-18 | 12-21 | 12-25 | 4-day mean Δfleet |
| --- | --- | --- | --- | --- | --- |
| truthful | 583.00 | −181.81 | 283.75 | 492.90 | — |
| `all_600` | 0.00 | 31.28 | 0.00 | 0.00 | −286.64 |
| `all_1500` | 0.00 | 0.00 | 0.00 | 0.00 | −294.46 |

The clearing stays feasible and load is served without the fleet, which is the
"no storage" counterfactual and confirms that an uncoordinated wide ask is not
a market-wide strategy: it collects nothing and removes the fleet's arbitrage.
The single-unit arms of §4.2 are the relevant ones for the cap question.

### 4.5 The charge leg

Two families, because the first is confounded and the second is not.

`charge_<value>` declares a charge ask and withdraws the discharge leg, so its
loss includes the revenue that a discharge would have earned:

| arm | 12-04 | 10-18 | 12-21 | 12-25 | 4-day mean own Δ |
| --- | --- | --- | --- | --- | --- |
| `charge_150` | −42.31 | 0.00 | −42.11 | −52.29 | −34.18 |
| `charge_600` | −244.88 | −77.41 | −42.22 | −263.96 | −157.12 |

`cp<value>_dp300` holds the discharge ask at 300, which §4.2 shows is active, so
the only moving part is the charge ask:

| arm | 12-04 | 10-18 | 12-21 | 12-25 | 4-day mean own Δ | mean Δfleet |
| --- | --- | --- | --- | --- | --- | --- |
| `cp0_dp300` (= `ess17_300`) | +67.12 | +8.91 | −60.86 | −56.33 | −10.29 | −4.18 |
| `cp150_dp300` | +24.78 | +8.65 | −103.17 | −108.62 | −44.59 | −38.92 |
| `cp250_dp300` | +35.63 | +8.91 | −102.91 | −126.81 | −46.30 | −42.39 |

Raising the charge ask from 0 to 150 costs 34.3 CNY/day of own payoff against an
unchanged discharge ask; to 250 costs 36.0. The loss is concentrated where the
unit charges: on 2021-12-21 it pays to charge 0.70–0.94 MWh and cannot recover
it, which is why the two low-price days lose 103–127 CNY. The box's 150 cap on
the charge leg is therefore not truncating anything profitable.


## 5. The map's resolution, and what a wider cap does to it

The map multiplies the whole price axis by `high`, so every price-space quantity
scales with the cap. `m3_map_resolution.py` reports the consequences against
the highest storage-bus LMP the measured days actually clear — 710.9 CNY/MWh on
2021-10-18, rounded up to 712 for the table — and against the frozen exploration
settings (`price_noise_std = 0.5` on the quote logits).

| cap | core span (CNY) | CNY per logit | CNY per σ | levels over the useful band | useful top at z |
| --- | --- | --- | --- | --- | --- |
| 300 | 3.0 – 297.0 | 58.8 | 29.4 | 10.1 (**over 0–297 only**) | unreachable, core ends at 297 |
| 400 | 4.0 – 396.0 | 78.4 | 39.2 | 10.1 (**over 0–396 only**) | unreachable, core ends at 396 |
| 600 | 6.0 – 594.0 | 117.6 | 58.8 | 10.1 (**over 0–594 only**) | unreachable, core ends at 594 |
| 900 | 9.0 – 891.0 | 176.4 | 88.2 | 8.1 | 1.485, inside the linear core |
| 1200 | 12.0 – 1188.0 | 235.2 | 117.6 | 6.1 | 0.476 |
| 1500 | 15.0 – 1485.0 | 294.0 | 147.0 | 4.8 | −0.129 |

Read down the columns:

- **Reach.** At 300 the map cannot express an ask above 297, while the measured
  market pays up to 712 at a storage bus. At 600 the ceiling is 594 — still
  short of the highest measured price. Full reach needs a cap above ~720; 900
  covers it with 179 to spare.
- **Resolution is flat until the cap passes the useful band.** In logit units
  the core always holds 10.2 σ-steps (0.196 × 2.5 × 2 / 0.098); what changes is
  how much *price* a step buys. Up to 600 the number of distinguishable levels
  over the reachable band stays at ~10 and only the reach grows. At 900 it is
  8.1 over the full useful band; at 1500 it is 4.8, and just over half the core
  (773 of its 1470 CNY) lies above anything the market pays.
- **Exploration coarsens linearly.** `price_noise_std = 0.5` on the logit means
  a 29 CNY step at cap 300 and a 147 CNY step at cap 1500. The day's own
  LMP spread (309 to 712 across days, 202 to 414 in daily means) is of that
  order, so at 1500 the continuous exploration alone moves the ask by roughly
  a whole market regime.

Saturation is not the current problem: candidate 009's round-2 declaration is
exactly the truthful vector (M2 §6.5), so its box utilisation is 0 on every
entry and `rl_da_gate_v7`'s saturation statistics have nothing to report. The
resolution numbers above are therefore a statement about what a *wider* box
would do to an actor that had started to move, not about a policy that is
currently pinned at an edge.

## 6. A clamp is not the parameterisation

Four call sites read the cap, and they read it for four different purposes:

1. `da_quote_map_v5.forward_policy_v5` — the ask's **scale**.
2. `rl_spec_v7.ACTION_STORAGE_QUOTE_V5.bounds` — the **clip** in
   `rl_da_env.step`.
3. `DAGateTrainerV7._anchor_tensor` — divides the deviation by
   `ACTION_BOX_HIGH` before squaring, so the frozen
   `CALIBRATED_DEV_PENALTY = 0.10` is expressed in **box-normalised** units.
4. `DAGateTrainerV7`'s exploration — the Bernoulli sampler draws a leg's price
   as `ACTION_BOX_HIGH[2*leg] * U(0,1)` or, on half the draws,
   `ACTION_BOX_HIGH[2*leg] * U(0.8, 1.2)`, and the calibration exposure draws
   uniformly over the same box.

The third is the one that makes "just change the number" unsafe. For the same
300 CNY ask, the normalised squared deviation is `(300/300)² = 1.00` today and
`(300/1500)² = 0.04` at a 1500 box: the regulariser loses 25× of its pull while
the payoff signal is unchanged. A v8 run with only the cap raised would look
freer for a reason that has nothing to do with the market, and the frozen
`CALIBRATED_DEV_PENALTY` would no longer mean what
`docs/2026-09-18-dev-penalty-calibration.md` measured it to mean — it was
selected on a B3 + SOCP day against that exact normalisation.

The second and first are the pair described in §1. The fourth is the noise
column of §5. So a widening needs, at minimum: a new candidate id, consistent
values at all four sites, an updated `test_rl_spec_v7.py` (which pins
`discharge_price: (0., 300.)`) and `test_da_quote_map_v5.py` (which pins an
open gate at zero logit to half the box, `q[2] = 150`), and a re-run of
`calibrate_dev_penalty_v7.py` on the
new normalisation with its result recorded in a new calibration doc rather than
edited into the existing one.

The codebase also asserts the coupling deliberately:
`tests/test_da_quote_map_v5.py::test_the_map_and_the_spec_declare_one_box`
requires `spec.bounds[name] == (0.0, ACTION_BOX_HIGH[name])` for all four
entries. That test is not incidental — it is the statement that the map and the
spec describe one box, and any V8 has to decide whether to keep it.

Two decisions follow, and they are separate:

- **Structure.** Keep one number for the map scale and the box high, as today.
  Decoupling them (map 900, box 1500) would let the box be rule-strict while the
  map stayed resolvable, but it breaks the asserted invariant for a flexibility
  nothing here needs, and it leaves the env's clip permanently inert. Rejected
  as more machinery than the problem.
- **Value.** 900 rather than 1500. 900 covers the measured 712 ceiling with the
  top inside the linear core (8.1 distinguishable levels per §5) while 1500
  puts just over half its core (773 of 1470 CNY) above any price the market
  pays, leaving 4.8 levels over the useful band and a 147 CNY exploration step.
  A 900 box cannot express a legal 1500 declaration, but a 1500 declaration is
  not an economic action in this market — §4.2 shows it is a withdrawal — so
  nothing payable is lost.

## 7. The two legs are not symmetric

Under the rule both curves live in the same `[0, 1500]` band (§2.3), so there
is no clause that caps the charge leg below the discharge leg. Our box caps
charge at 150 and discharge at 300, and only the discharge cap is the
interesting one:

- **The charge leg's aggressive direction is downward.** A storage unit buying
  wants to pay *less*; the box's floor is 0, which is both the rule's floor and
  the truthful declaration, so the profitable direction is fully available
  today and no widening can add to it.
- **Every measured upward charge move loses money.** `charge_150` (discharge
  leg withdrawn) loses 42–52 CNY/day on three of the four days and is 0.00 on
  the fourth; `charge_600` loses on all four, −42 to −264. M2's
  `charge_bid` arm, which raised the charge bid with the discharge leg left
  truthful, lost 10.45 CNY/day over four days for the same reason: a higher
  charge bid shortens the spread a cycle has to recover wear from.
- **The ordering, not the bound, couples the legs.** `min(discharge) >
  max(charge)` means an ask of 1500 is legal with a charge cap of 150
  (1500 > 150), so leaving the charge leg alone does not block a wide ask.

Recommendation: keep `charge_price` at `[0, 150]` and record it as a
deliberate narrowing with no rule basis, exactly as `R-45` already describes
the whole box. If a future candidate wants charge asks above 150 it must raise
the discharge ask with them and re-measure; the current evidence says that move
costs money.

The one measured gap is that `charge_<value>` withdraws the discharge leg, so
the charge loss in that arm is confounded with lost discharge revenue. The
`cp150_dp300` and `cp250_dp300` arms remove that confound by holding an active
ask; their result is in §4.5.

## 8. Four dimensions against ten segments

The rule's storage declaration is a step function over output: up to ten
segments, each a `[start, end, price]` triple, both legs declared daily
(附件六 第六节). Our action is four numbers per unit per block: a price and a
quantity per leg. The comparison has three parts, and only the first is about
segment count.

1. **Segment count is not the constraint.** Art 54 requires each step to be at
   least 0.1 MW and the last endpoint to be the rated power; our units are
   0.4 MW, so at most four segments fit and N≤10 can never bind. `R-46` already
   records this ("0.4MW 单元至多 4 段"). What a four-segment 0.4 MW curve buys
   over a one-segment one is 4 prices instead of 1 for the same energy, i.e. a
   finer supply function.
2. **Our clearing has no segment structure at all.** `StorageBid` carries
   `charge_quantity_mw`, `discharge_quantity_mw`, `charge_price_cny_mwh` and
   `discharge_price_cny_mwh`, each an array over periods. One price and one
   quantity per period. A multi-segment curve would require the clearing to
   accept a curve, and the quantity field is a volume cap rather than a segment
   endpoint — the rule expresses withholding as a high price on the top
   segment, not as a reduced endpoint. So the current legal subset is 2 degrees
   of freedom per leg per period against 7 for a four-segment daily curve
   (4 prices + 3 interior endpoints).
3. **The timing dimension runs the other way.** A real storage unit declares
   once, before the D-1 10:30 gate (Art 42), for the whole day. Our actor
   re-quotes every block, 24 times a day, conditioning on the LMPs it has
   already seen. In *time* the model is strictly more expressive than the rule;
   in the price-quantity plane it is strictly less.

Part 3 is the one that matters for the cap question, and it cuts against reading
§4's per-day optima as achievable strategy. A rule-faithful unit must commit one
curve per day, so it cannot ask 400 on a 621-CNY day and 300 on a 402-CNY day;
it must pick one level for both. The sweep measures the value of *conditioning
on the day*, which the model permits and the rule does not. Widening the cap
addresses the level, not that gap.

## 9. What this implies for V8

The two prerequisites of the brief are complete: §1 established that 300 is the
effective cap and that it is two frozen literals plus a post-map clip, and §2
established the rule's band, its daily publication and its settlement limits.
On that basis, and subject to a new candidate id and an explicit re-freeze:

**Recommended shape** — one box, 900:

- `rl_spec_v7` (new spec version): `discharge_price: (0.0, 900.0)`;
  `charge_price: (0.0, 150.0)` unchanged, with §7's reasoning recorded;
  quantities unchanged.
- `da_quote_map_v5` (new module version): `ACTION_BOX_HIGH[2] = 900.0`, moved
  with the spec so the one-box invariant and its test still hold. The map's
  core then ends at 891 and its supremum approaches 900, i.e. the same
  relationship to the box as today (map approaches, box bounds).
- `calibrate_dev_penalty_v7.py` is re-run, because the normaliser moved from
  300 to 900 and the frozen 0.10 was selected against the old one. Its new
  result goes in a new calibration document; the existing one is not edited.
- Exploration: `price_noise_std` may stay at 0.5 (the step becomes 88 CNY/σ
  instead of 29). If it is left alone, record it as a changed exploration
  scale rather than a re-tuned one; if it is rescaled to 0.167 to hold 29
  CNY/σ, record that the logit-space exploration narrowed. Either is defensible;
  silently keeping the number and calling the setup unchanged is not.
- `local_da_days.window_day`'s positional `0., 600.` must move to at least 900
  for the box to be usable at all; a 900 declaration above 600 fails validation
  before the solve today.
- Tests: `test_rl_spec_v7.py` pins `(0., 300.)`; `test_da_quote_map_v5.py` pins
  the half-box quote at 150 and asserts the one-box invariant. Both move with
  the candidate. `test_rl_da_gate_v7.py` derives its corner from
  `ACTION_BOX_HIGH` so it survives, but its "anchor is 4 at the far corner"
  assertion now means 4 at 900 CNY, which is worth a second look. The manifest's
  `source_sha256` set and pinned tests move with the new candidate;
  `test_da_quote_map_v5.py` is currently **not** in the manifest's test list,
  which is its own gap given the map is pinned source.

**What the widening will not do.** It will not make a trained actor mark up.
Dividing each day's own gain by the reward scale 100 and the 24 blocks, the best
measured deviation at the current cap is 0.028 (67.12 CNY on 2021-12-04, M2's
experiment E reproduced in §4.3); at cap 400 the best day is 114.69 CNY, i.e.
0.048 per block — still below the hinge floor's measured range 0.099–0.175. No
cap in the six changes that: at 600 and
above the unit earns exactly 0.00 because it stops trading, and 0.00 is below
truthful on the three days truthful earns and above it on the seven it loses.
So the rationale for V8 is fidelity — the market permits 1500, our learner
cannot express even the 400 that pays — and the markup question stays where M2
left it, in the advantage signal and the anchors. Recommending V8 be gated on a
signal-side fix, or on an explicit decision to accept that a wider box will stay
inert, is the honest sequencing.

**What V8 should not do.** It should not lift the clearing's band to 1500 as a
convenience. The band is a market parameter published per day (Art 41(6)); the
model has no place to hold a published value, and a constant 1500 is a different
claim from a constant 600 — neither is the rule. If the band moves at all it
should move with a declared source date, and §2.2's two settlement limits
(200–1500 and 234.6–547.4) should be recorded as unimplemented in the same
breath.

## 10. Verdicts, gaps, reproduction

### 10.1 Claim by claim

| claim | evidence | status |
| --- | --- | --- |
| 300 is the effective discharge cap | `ACTION_BOX_HIGH[2] = 300` and `g < 1`; `rl_spec_v7` bounds `(0, 300)`; the env clips to the spec after the map | PASS |
| The map and the spec are independent literals | `forward_policy_v5` reads the map constant; `rl_spec_v7` declares its own dict; neither imports the other's value | PASS |
| The clearing rejects quotes above 600 | `m3_smoke` raised `Bid price is outside the declared research interval` at 900 before the band patch | PASS |
| The clearing's band is validation-only | the only `bid_price_upper` reads are in `validate_day`; no clamp in `local_da_clearing` | PASS |
| V2.2 states a 1500/0 declaration band | Art 45, line 651 of the extraction | PASS |
| The day's band is published D-1 and adjusted dynamically | Art 41(6) lines 623–624; Art 176 lines 1962–1966 | PASS |
| Both storage curves share the declaration band | Art 54; 附件六 第六节 说明 5 | PASS |
| The annex requires `min(discharge) > max(charge)` | 附件六 第六节 说明 3, lines 4878–4879 | PASS |
| The truthful vector violates that ordering | M2 counted 288 probe violations per day | PASS |
| A 0.4 MW unit can declare at most 4 segments | Art 54's 0.1 MW minimum step and rated endpoint; also `R-46` | PASS |
| The clearing has no segment structure | `StorageBid` carries four arrays over periods | PASS |
| 300→400 raises own payoff on the high-price days | +38.26 and +41.81 CNY on the two days of §4.2 | PASS |
| An ask above the day's ceiling withdraws the unit, and above 611 the outcome no longer depends on the cap | §4.1 ceilings 209–611; §4.2 rows 600–1500 show no dispatch and own payoff 0.00, with one 0.012 MWh round-level dispatch at 600 | PASS |
| A fleet-wide 600 or 1500 ask zeroes the fleet payoff | §4.4, both arms | PASS |
| Raising the charge ask costs money | §4.5, both families | PASS |
| Cap scaling costs resolution | §5, `m3_map_resolution.py` | PASS |
| The cap change is a four-site, two-literal change | §6 | PASS |
| Widening alone cannot make a trained actor mark up | arithmetic from M2's hinge floor and §4.2's best advantage | INFERRED from M2 §Q8's measured floor |
| The rule's daily band has a historical numeric series | no extraction of any D-day publication exists in the repo | BLOCKED |

### 10.2 Not tested, and what it risks

- **Caps 900 and 1200 on all ten days** — measured on four days only. The six-cap
  design is complete on the four-day slice; the ten-day comparison covers
  300/400/600/1500. *Risk:* low, because every cap above 611 is behaviourally
  identical to withdrawal, which is cap-independent; only 600 still clears at
  all, and only 0.012 MWh on one day.
- **A charge ask above 300 paired with an active, higher discharge ask** — not
  measured. 附件六 说明 3 requires `min(discharge) > max(charge)`, so such a
  pair forces the discharge ask above 300 too, and §5's measured prices mean a
  charge ask that high rarely clears. *Risk:* low for the cap question, which
  is about the discharge leg. The measured `cp250_dp300` already costs 36.0
  CNY/day against `cp0_dp300` (§4.5) and the loss grows with the charge ask,
  so the charge leg's 150 ceiling is not what binds.
- **The rule's nodal settlement floor (200) and secondary limit
  (234.6–547.4)** — not implemented in our clearing and not measured.
  *Risk:* medium. On one of the ten validation days the measured mean nodal
  price is 202.2, below the secondary limit's floor, so the real rule would
  raise it; a withholding strategy that profits from a suppressed price would
  be worth less in the real market than in the model.
- **Whether the box is what stops the learner** — no training was run. *Risk:*
  the §9 arithmetic says it is not, but that is an inference from M2's hinge
  floor, not a measurement of a v8 run.
- **The real D-day published bands** — BLOCKED: they are published on the
  trading platform and no extraction of any day's publication exists here.
  *Risk:* the constant 1500 may be a ceiling that the operator routinely
  publishes below; if so, a v8 box at 1500 would still overstate the real room.

### 10.3 Reproduction

The clearing python is `output/runtime/load_market_20261113/Scripts/python.exe`
(the repository `venv/` is unusable; this interpreter has Gurobi and pandapower
and no torch). The map script needs torch instead.

```bash
P=reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype
M=reports/market_mechanism_audit/M3_bid_cap_sensitivity_2026-11-25/prototype
PYTHONPATH=$P:src output/runtime/load_market_20261113/Scripts/python.exe \
  $M/m3_cap_sweep.py --arms cap --out tmp/m3_cap.json
PYTHONPATH=$P:src output/runtime/load_market_20261113/Scripts/python.exe \
  $M/m3_cap_sweep.py --arms cap --caps 300,400,600,1500 \
  --days 2021-11-12,2021-12-06,2021-12-07,2021-12-08,2021-12-14,2021-12-30 \
  --out tmp/m3_cap_rest.json
PYTHONPATH=$P:src output/runtime/load_market_20261113/Scripts/python.exe \
  $M/m3_cap_sweep.py --arms cap --caps 300 \
  --days 2021-11-12,2021-12-06,2021-12-07,2021-12-08,2021-12-14,2021-12-30 \
  --out tmp/m3_cap_300rest.json
PYTHONPATH=$P:src output/runtime/load_market_20261113/Scripts/python.exe \
  $M/m3_cap_sweep.py --arms all --out tmp/m3_all.json
PYTHONPATH=$P:src output/runtime/load_market_20261113/Scripts/python.exe \
  $M/m3_cap_sweep.py --arms charge --out tmp/m3_charge.json
PYTHONPATH=$P:src output/runtime/load_market_20261113/Scripts/python.exe \
  $M/m3_cap_sweep.py --arms charge_at_300 --out tmp/m3_charge_at_300.json
PYTHONPATH=src python $M/m3_map_resolution.py tmp/m3_map_712.json 712
```

Cross-check: the cap-300 arm's four-day deltas (+14.65, +71.15, −48.62, −53.91)
and its ten-day totals (+37.20 fleet, +31.93 own) reproduce M2's experiment E
exactly through a different script and a different day loader, which is what
lets §4.3 combine the two.

### 10.4 What was not modified

This audit edited nothing under `src/`, `tests/` or `reports/v2_cy_jn_2025/`,
created no run directory, and launched no training. Everything it wrote is under
`tmp/` and this report's own directory. Candidate 009, the seven manifest
directories and every `runs/FORMAL_*` tree are untouched by it.

The sweep reads the tree that candidate 009 pins, not a variant of it:

```
PYTHONPATH=src python src/run_formal_training.py --check
-> all_pass: true, code_sources_match: true, code_tests_match: true,
   status: GO_FORMAL_TRAINING, accepted_candidate: V7_candidate_009,
   config_sha256: 07ab27f7…
```

So the clearing and settlement the arms call is the one the frozen protocol
names. The single deliberate deviation is §3's `bid_price_upper` replacement on
the returned day object, which is in-process in the prototype and touches no
pinned file.

