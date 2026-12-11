# M6: the V8 action space

Date: 2026-11-25. Scope: one storage unit's declared day curve as a V8 policy
would emit it — a dense exploration box, an independent search branch to the
legal ceiling, a legality projection, an exploration sampler, an anchor
normaliser and a recalibrated deviation weight. No environment is changed in
this round; §8 states the dependency that wiring it would need.

Implementation: `src/da_quote_map_v8.py` (map, legality, sampler, anchor),
`src/rl_spec_v8.py` (the action spec and the legal band),
`src/calibrate_dev_penalty_v8.py` (the weight). Tests:
`tests/test_da_quote_map_v8.py` (10), `tests/test_rl_spec_v8.py` (4).

Verdicts as in `.claude/rules/reporting.md`.

## 0. Answers

| # | Question | Answer | Status |
| --- | --- | --- | --- |
| 1 | Is there an independent V8 workspace? | Yes: every V8 file is a new module with its own names; nothing in `src/` that the frozen manifest pins is edited, and `storage_quote_v5` stays registered. | PASS |
| 2 | Does the discharge leg explore densely to 900? | Yes: the map multiplies a logit fraction by 900 inside `|z| <= 2.5`, giving 176.4 CNY/MWh per logit — three times the v5 map's own 300-cap resolution. | PASS |
| 3 | Can the policy still search the legal 0–1500 range? | Yes: past `Z_CORE` a saturating tail carries the price from 900 towards 1500. It is reachable (the map reaches 1499.3 at z = 20) but never exact. The clearing band is 0–600, so the *cleared* range is still 600 until §8's env change. | PASS for the map; BLOCKED for the clearing band |
| 4 | Is the charge leg parameterised independently? | Yes: its own logit, its own dense box `[0, 150]`, its own tail to 1500. | PASS |
| 5 | Is 150 written as a regulatory limit? | No. `DENSE_BOX_HIGH[0]`'s docstring and `rl_spec_v8`'s module docstring both say it is the charge leg's dense exploration range; `第四十五条` names the `[0, 1500]` band and `附件六 第六节 说明 5` binds every quote to it. | PASS |
| 6 | Do the map, the spec, the anchor and the sampler agree on one box? | Yes: one constant `DENSE_BOX_HIGH`, imported by all four call sites; no second literal exists (grep in §5). | PASS |
| 7 | Is the quote curve legal? | The ordering projection applies `附件六 第六节 说明 3`'s `min(discharge) > max(charge)` only when both legs carry a price, and leaves the truthful vector untouched. Two rule questions stay open and are not adjudicated: the charge-curve monotonicity conflict (M4 §7) and whether a quantity below rated capability is a legal declaration (`说明 1`; §3). | PASS for ordering; BLOCKED for the two readings |
| 8 | Is the deviation weight recalibrated for the new box? | Yes, by the frozen v7 rule on the v8 map: selected `0.10`, gradient share 0.472; `0.50` and `1.00` collapse the actor to truthful. | PASS (§5) |
| 9 | Are mapping, boundary, monotonicity and gradient tested? | Yes: 14 tests across the map and the spec. | PASS |

The number to keep: **the v8 dense box loses 8/9 of the old regulariser's
strength on the discharge leg** — the anchor's denominator on that leg triples
from 300 to 900 — so the v7 weight `0.01` would be a different regulariser.
The recalibration in §5 re-derives it and selects `0.10`.

## 1. Why the box moves

The v5 map multiplies the logit fraction by `(150, 0.4, 300, 0.4)`
(`da_quote_map_v5.ACTION_BOX_HIGH`). The rule's declaration band is
`[0, 1500]` (`第四十五条` line 651: `电能量申报价格上限 1500 元/兆瓦时，下限 0
元/兆瓦时`), yet the v5 map cannot put the discharge ask above 300 at any
logit. M3 measured what that costs (`reports/market_mechanism_audit/
M3_bid_cap_sensitivity.md`): on ten days a cap of 400 beat 300 by
+13.76 CNY/day of one unit's payoff, and everything from ~611 up is
indistinguishable from a total withdrawal — the unit's **refusal switch**. An
action space that stops at 300 cannot express refusal on days whose ceiling
falls between 300 and 400.

V8 therefore separates two ranges that v5 conflated:

* the **dense box** — where the policy probes at useful resolution;
* the **legal band** — where a declaration may sit, reachable only coarsely.

## 2. The map

`forward_policy_v8` reuses `da_quote_map`'s gate estimator and fraction map
unchanged and extends only the price branch:

```
price(z) = dense_high * g(z) + (1500 - dense_high) * t(z)
t(z)     = u^2 / (u^2 + T^2),   u = max(z - Z_CORE, 0),  T = TAIL_T = 2
```

* `g` is the frozen linear-core / quadratic-tail fraction, so inside
  `|z| <= 2.5` the price is the v5 map scaled to the new box;
* `t` leaves `Z_CORE` with zero slope, so the price's derivative is continuous
  where the branches meet (the dense branch keeps its core slope 0.196·high);
* `t` approaches 1 asymptotically: the ceiling is approached, never attained.

Measured on the current code (finite-difference, 0.001 logit):

| Leg | dense slope | peak tail slope | z for 300 | z for 611 | z for 900 | z for 1200 | max reachable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| discharge | 176.4 | 195 at z=3.65 | −0.85 | 0.91 | 2.62 | 4.50 | 1499.3 |
| charge | 29.4 | 438 at z=3.65 | 3.21 | 3.94 | 4.74 | 6.24 | 1498.4 |

Readings:

* the discharge leg's dense zone resolves 176 CNY per logit; the tail's slope
  peaks at 195 near 1080 and then decays (22 at 1430, 5 at 1474), so 900–1200
  is finely resolved and 1400–1500 is coarse;
* the charge leg's dense zone resolves 29 CNY per logit; its tail carries 1350
  of headroom over the same shape, so a single σ = 0.5 step moves ~220 CNY
  there. The tail is a *reachability* branch for the charge leg, not a search
  zone — which is consistent with M3 §7's finding that every measured upward
  move on the charge side loses money;
* 611 (the measured refusal threshold) sits at z = 0.91, inside the dense
  zone, so the v8 actor can express refusal at dense resolution.

The ceiling: `1500` is never reached exactly; the maximum at z = 20 is 1499.3.
A policy that needs "above the clearing band's top" does not need the literal
1500, only a quote above 600, which is z ≈ 0.91.

`shortcut:` the tail's shape (`u²/(u²+T²)`, `T = 2`) is chosen for zero join
slope and a monotone approach; it is not fitted to any measured price. If a
future run shows the policy wants fine control above 1200, give the tail its
own second core rather than reducing `T`.

## 3. Legality

Three rule requirements; only the first is implemented as a projection:

1. **Ordering** — `附件六 第六节 说明 3`: `min(discharge) > max(charge)`.
   `quote_curve_legal` enforces it when both legs carry a positive price
   (`discharge = max(discharge, charge + 0.01)`), and does nothing otherwise.
   The truthful vector is `(0, 0.4, 0, 0.4)` — charge price 0 with a closed
   gate, discharge price 0 with a closed gate — and is outside that region by
   construction, exactly as the v5 protocol's truthful arm is. A closed leg
   posts price 0 with full quantity, so it does not "price"; the projection
   therefore does not touch it.
2. **Monotonicity ambiguity** — `第五十四条`'s body says the quote curve must be
   non-decreasing with output, while `附件六 第六节 说明 3` says the charge
   curve is non-increasing and the discharge curve non-decreasing. M4 §7
   records this as an unresolved conflict and refuses to self-adjudicate. V8
   emits a **single-segment** curve per leg (start 0, end at the declared
   quantity), so every monotonicity reading agrees on what V8 declares; the
   ambiguity would only bite a multi-segment curve. This is stated, not solved.
3. **Quantity withholding vs `附件六 第六节 说明 1`** — the annex says the last
   segment's end equals the unit's maximum charge/discharge capability. The
   model's quantity leg quotes a *maximum offered quantity* that can sit below
   the 0.4 MW capability (the v5 protocol already does this), which is legal
   only under the reading that "capability" means the capability available in
   that period (an energy-limited unit with low SOC cannot deliver 0.4 MW for
   the period). Under the literal rated-capability reading, withholding must be
   by price, not by quantity. V8 does not adjudicate it: the action keeps the
   quantity leg because the environment already has one, and the refusal this
   project actually measures is a **price** refusal (M3's switch at ~611),
   which is legal under either reading. `BLOCKED` on a published Q&A.

## 4. The exploration sampler

`explore_legal_tail(quotes, gates, rng, fraction)` is a separate event, not a
widening of the trainer's own noise: with probability `fraction` per open leg,
the leg's price is redrawn uniformly over `(dense_high, 1500]`, then the
ordering projection is applied. Purpose: the replay buffer must contain tail
actions *before* the actor learns to climb into the tail, otherwise the tail's
critic is trained on an empty region. The trainer's own Gaussian noise stays
inside the dense box.

## 5. The anchor and its recalibration

`anchor_deviation` is the sum of squared box-normalised deviations from
truthful, divided by the dense box's width:

```
d(a) = sum_i ((a_i - truthful_i) / dense_high_i)^2,  averaged over units
```

Consequences of the new box, stated rather than hidden:

* the discharge price's denominator triples (300 → 900), so the same absolute
  price deviation costs **1/9** of what it cost under v7;
* a tail action reads `d > 1` by design, because it really is further from
  truthful than the dense box — the regulariser prices distance, not direction
  (this is deliberately **not** `rl_da_td3.normalized_deviation`'s sign-aware
  form, which is a learning regulariser, not an anchor);
* the gate term (`DAGateTrainerV7._gate_anchor`) is unchanged and is added to
  the quote term, so the v8 anchor is `anchor_deviation(quotes) +
  _gate_anchor(probs)`.

The tail's anchor cost is **asymmetric**, and the asymmetry is a consequence
worth stating:

| Action | `anchor_deviation` |
| --- | --- |
| truthful | 0 |
| discharge at 900 (dense top) | 1.0 |
| discharge at 1500 (ceiling) | 2.78 |
| charge at 150 (dense top) | 1.0 |
| charge at 1500 (ceiling) | 100.0 |

A charge-tail action is 36× as far from truthful in box units as a
discharge-tail action, because the charge box is 150 wide against a 1500
ceiling. Under a positive anchor the charge leg's legal-band search is
therefore nominal rather than practical. That is consistent with M3 §7 (every
measured upward charge move loses money), but it is a property the calibration
weight is chosen against: a selected positive weight implies the charge tail
stays closed in practice, and that is not a defect of the map.

The weight is selected by the frozen v7 procedure, not a new one:
`calibrate_dev_penalty_v8.calibrate` probes the same `LAMBDA_GRID`
`(0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)` on the same fixed day, with
`PROBE_STEPS = 200`, `HINGE_SAMPLES = 16`, and leaves the choice to
`calibrate_dev_penalty_v7.select_v7`.

**Result.** Measured on the fixed day with the module's own
`_fixed_setup` / `_probe` / `select_v7` (`calibrate_dev_penalty_v8`), 200 probe
steps per weight, run with one torch thread. (Thread count changes the CPU cost
by an order of magnitude on these small graphs; whether it changes the values at
the recorded precision is `INFERRED`, not measured — the probe reseeds per
weight and the selection reads ratios.)

| λ | anchor gradient share | mean quantity (MW) | quote spread | price deviation | corner fraction |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.000 | 0.350 | 183.2 | 1.325 | 0.812 |
| 0.01 | 0.047 | 0.400 | 158.8 | 0.954 | 0.875 |
| 0.05 | 0.236 | 0.399 | 151.3 | 0.804 | 0.812 |
| **0.10** | **0.472** | **0.400** | **159.4** | **0.669** | **0.938** |
| 0.25 | 1.181 | 0.400 | 159.5 | 0.670 | 0.938 |
| 0.50 | 2.362 | 0.400 | 0.0 | 0.000 | 1.000 |
| 1.00 | 4.725 | 0.400 | 0.0 | 0.000 | 1.000 |

**Selected weight: `0.10`, anchor gradient share `0.472`.** The rule
(`select_v7`) takes the largest admissible weight: the no-penalty reference
spread is 183.2, so the floor is 128.2; `0.10` keeps 159.4, quotes 0.400 MW on
average and claims 0.472 of the economic gradient against the 0.50 cap.
`0.25` is rejected on the share alone (it is the same policy as `0.10` at
2.5× the weight, exactly as the arithmetic predicts: 2.5 × 0.472 = 1.181).
`0.50` and `1.00` **collapse the actor to truthful** — spread 0, price
deviation 0, corner fraction 1.0 — which is the V7 collapse reproduced by the
anchor, and the reason the cap exists.

Two notes on reading the number:

* `0.10` happens to equal `rl_td3.CALIBRATED_DEV_PENALTY`, but the two are
  different regularisers on different boxes selected by different rules; the
  agreement is not an equivalence and nothing should depend on it.
* the margin to the 0.50 cap is 0.028, so a material change to the box or the
  probe day can flip the selection to the next lower weight. The record is the
  measurement, not the number.

One box, four agreeing call sites (no second literal):

| Site | Reads |
| --- | --- |
| `forward_policy_v8` (train) | `DENSE_BOX_HIGH` |
| `forward_policy_v8` (eval, via `target_quotes_v8`) | `DENSE_BOX_HIGH` |
| `explore_legal_tail` | `DENSE_BOX_HIGH` and `LEGAL_CEILING` |
| `anchor_deviation` | `DENSE_BOX_HIGH` and `TRUTHFUL` |

`grep -rn "900\|1500" src/da_quote_map_v8.py src/rl_spec_v8.py` returns only
the constants' definitions and docstrings, never a second hard-coded box.

## 6. The action spec

`rl_spec_v8.ACTION_STORAGE_QUOTE_V8` registers `storage_quote_v8`, version 8,
bounds = the dense box, truthful = `(0, 0.4, 0, 0.4)`. `LEGAL_BAND = (0, 1500)`
is exported separately and is **never a clip**; it exists for the tail
sampler's documentation and for the future env wiring. `storage_quote_v5`
remains registered, so nothing that names the old action breaks.

## 7. Tests

`tests/test_da_quote_map_v8.py` (10):

| Test | What it pins |
| --- | --- |
| `test_the_dense_zone_is_the_v5_map_scaled_to_the_v8_box` | mapping: the core is `high * g(z)`, not a new function |
| `test_a_closed_leg_declares_truthfully` | boundary: a closed gate is price 0, full quantity |
| `test_the_price_never_leaves_the_legal_band_and_the_tail_is_reachable` | boundary + monotonicity: 0 ≤ price ≤ 1500 over z ∈ [−8, 20], non-decreasing, tail reachable |
| `test_the_far_tail_moves_less_per_logit_than_the_core` | the far tail is a search branch, not a second dense zone |
| `test_the_quantity_stays_inside_the_unit_and_falls_with_withholding` | boundary: 0 ≤ quantity ≤ 0.4 |
| `test_an_open_curve_is_ordered_and_the_truthful_point_is_untouched` | legality: ordering applies; truthful untouched |
| `test_the_ordering_projection_never_moves_an_already_ordered_curve` | legality: idempotent |
| `test_the_price_gradient_is_positive_and_finite` | gradient: d(price)/d(z) > 0 and finite at z ∈ {−2, 0, 2, 5} |
| `test_the_anchor_is_zero_at_truthful_and_counts_the_tail_beyond_the_box` | anchor: 0 at truthful, 1 at the dense top, > 1 in the tail |
| `test_the_tail_sampler_draws_above_the_dense_box_and_stays_legal` | sampler: draws above the dense box, stays legal, fraction 0 is identity |

`tests/test_rl_spec_v8.py` (4): registration, bounds = dense box < ceiling,
truthful = the v5 vector, legal band = the rule ceiling and not a clip.

Command and result:
`python -m pytest tests/test_da_quote_map_v8.py tests/test_rl_spec_v8.py -q`
→ **14 passed** (0 failed).

## 8. What this round does not do, and the dependency it leaves

* **The clearing band is still `[0, 600]`.** `local_da_days.window_day`
   declares `0., 600.` into `DayAheadInput.bid_price_lower/upper`. Any v8 quote
   above 600 fails validation *before* the solve, so the tail is expressible but
   not clearable until that band is widened. M3 §3 measured with the band
   replaced at `[0, 1500]`; V8's own env wiring must do the same. **BLOCKED**
   for this round by scope (no env change).
* **No environment is wired.** The map, spec, sampler and anchor exist as pure
   functions. A v8 env is the next round's work; this round's action space is
   validated by tests only.
* **No trained policy.** The actor that would use this box does not exist, so
   the box's *utilisation* under learning is `NOT_TESTED`.
* **The charge-curve monotonicity ambiguity is not resolved.** It is recorded
   in M4 §7; this module sidesteps it with a single-segment curve.
* **The quantity-withholding reading is not resolved.** Whether a quote below
   the unit's rated capability is legal (`附件六 第六节 说明 1`) is recorded and
   blocked in §3; V8's measured refusal is a price refusal, which is legal
   either way.

## 9. Verdicts

| Claim | Status |
| --- | --- |
| The dense box is 900 on the discharge leg and 150 on charge, both independent | PASS (map + spec + tests) |
| The legal 0–1500 range is reachable through the tail | PASS for the map; BLOCKED for clearing (§8) |
| 150 is not written as a regulatory limit | PASS (docstrings + `LEGAL_BAND` separate) |
| Ordering legality holds and the truthful point is untouched | PASS |
| Mapping / boundary / monotonicity / gradient tests exist and pass | PASS (14 passed) |
| The deviation weight is recalibrated | PASS — `0.10`, share 0.472 (§5) |
| A v8 quote above 600 clears today | **BLOCKED** — band is 0–600 |
| A trained v8 actor uses the box | NOT_TESTED — no v8 env |
