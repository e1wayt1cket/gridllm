# Why the upside over the truthful declaration is small

This note collects what the project knows about the size of the reward a
storage unit can earn by declaring something other than the truthful quote, in
the protocol-v7 local day-ahead market. It is background for the re-freeze in
`reports/audit_remediation_2026-11-15/REFREEZE_V7_009.md` and for any report
that quotes a `delta` against a baseline.

## The question

Protocol v7 trains each storage unit to choose four declared entries per block —
`charge_price`, `charge_quantity`, `discharge_price`, `discharge_quantity` — and
scores the day as the settled fleet payoff minus the same windows re-cleared with
every unit at its truthful declaration `(0, 0.4, 0, 0.4)`. The trained policies
converge to that declaration and the score is exactly `0.0`. This note states why
`0.0` is the top of the range rather than a failure to climb, and how large the
range is at all.

## The mechanism: a declared price is a dispatch filter, not a price

Settlement (`local_da_accounting.unit_cash`) pays a dispatched leg at the bus
LMP of the conditional solve:

```
revenue   = sum_t LMP_t * discharge_t * dt
purchase  = sum_t LMP_t * charge_t    * dt
degradation = sum_t (charge_t + discharge_t) * dt * 100 CNY/MWh
payoff    = revenue - purchase - degradation + inventory_value
```

The declared quotes do not appear in that arithmetic. They appear only in the
clearing objective (`local_da_clearing`):

```
objective += dt * ((discharge_price + degradation) * dis
                   + (degradation - charge_price) * ch)
```

So a unit's quote decides *whether and how much it is awarded*, never the price
it is paid. Under that rule:

- Posting `discharge_price > 0` makes the unit's output less attractive at the
  same LMP; the unit can only lose awarded volume, and the LMP it would have
  been paid is unaffected unless the unit is marginal.
- Posting `charge_price > 0` makes the unit's consumption less attractive; the
  unit buys less energy at a price it was profiting from when that price is
  below its inventory value.
- Falling below the truthful point is impossible: truthful is the low edge of
  the price legs and the full offer on the quantity legs.
- Closing a gate withholds the leg entirely, which is profitable only when the
  cleared price is worse than holding the energy — and the SOC constraint, not
  the quote, is what would have stopped the unit then.

The one channel that can pay is market power: if the unit is marginal, its own
quote moves the LMP and changes what every unit is paid. The fleet totals
`4 x 0.4 MW = 1.6 MW` against a `4.0 MW` import capability (3.0 MW scheduled
plus a 1.0 MW emergency segment priced 250 CNY/MWh above the external price), so
a single unit is small and seldom pivotal.

## The measurement: how large the range is

Eighteen validation days, seat-of-the-pants random declarations, scored against
the truthful re-clear of the same windows, fleet total per day
(`tmp/probe/random_control.py`, seed 7, one draw per seed):

| declaration | n | mean delta | sd | days > 0 |
| --- | --- | --- | --- | --- |
| uniform over the whole box, redrawn per block | 18 | -246.8 | 204.2 | 1/18 |
| uniform over the whole box, one draw per day | 18 | -405.3 | 267.4 | 1/18 |
| mild (quantity 0.3-0.4, price 0-50), per block | 18 | -3.8 | 31.5 | 8/18 |
| mild, one draw per day | 17 | +13.3 | 48.7 | 9/17 |

The range has two regimes. Withholding quantity is expensive — a few hundred CNY
per day. Keeping the offer full and only getting the prices wrong costs a few
CNY per day, and the sign is not stable: one fixed mild draw came out `+13.3`
on the mean, carried by a single day at `+178.8`.

That single day is the market-power channel, and it is the same phenomenon the
project recorded in a five-day sample as "the only positive case is 2021-12-07's
buyer monopoly, +238 CNY/day". It is real but it is not a strategy: it is a
property of one day's dispatch ordering, and nothing in a 12-dimension
observation says which day is which.

## The comparison that matters: headroom against critic noise

The reward is the block payoff divided by the fixed scale of 100
(`rl_da_gate_v7`), so a per-unit, per-block reward difference of `0.01` is one
CNY. Converting the table above:

| quantity | CNY per unit-block | reward units |
| --- | --- | --- |
| mild random, mean | -0.040 | -0.0004 |
| uniform random, mean | -2.571 | -0.026 |
| best single day of any arm | +1.862 | +0.019 |

The critic's TD residual, measured on the same training batch
(`tmp/probe/td_residual.py`), is `0.099` to `0.175` — 17% to 50% of its own
target. So the entire spread the actor could possibly climb toward, on a typical
day, is between **1/250 and 1/440** of the critic's own error, and even the most
favourable day on any arm is five times smaller than that error.

The consequence is not "training is under-tuned". It is that the signal does not
exist at the scale the critic operates on. A perfect policy and a bad policy
differ by less than the critic's residual per step; the Q difference the actor
is asked to order two actions by is a discounted sum of such gaps, so its
variance accumulates as fast as its mean.

## Why earlier positive numbers are not counterexamples

- The candidate-007 minimal run's round 3 recorded `+59.38` CNY/day. That was a
  partially trained policy whose deviations happened to gain on six of seven
  days, at a point where its price logits were saturated and its gate was
  nearly closed. Against the range above, `+59` is within one standard deviation
  of a *fixed random* declaration. It also did not survive the selection-rule
  change in candidate 008.
- `2021-12-07`'s `+238` and this block's `+178.8` day are the same mechanism.
  They are day properties, not policy properties.

## What this does not establish

- The sweep is one seed per arm over 18 days. It bounds the order of magnitude,
  not the distribution.
- The comparison arm in the reward is "truthful from the current state", so both
  arms of every delta share the policy's own trajectory. The numbers above are
  `policy vs truthful-from-here`, exactly what the reward measures; they are not
  `policy vs an independently run truthful day`.
- The three MIN runs used an 8-day validation subsample (`--validation-days 8`);
  the table here is the full 18-day block, so its means are not comparable to
  the `-57.4 / -417.4 / 0.0` round scores.
- Whether the flat region is genuinely flat or is smoothed by the MIP
  disjunction and the 300-second window budget was not separated. Both would
  make the surface flatter than the true optimum's neighbourhood.

## What would change the headroom

These are mechanism decisions, not training improvements:

1. **Pay-as-bid settlement.** If a dispatched leg is paid the declared price
   rather than the bus LMP, the declared price stops being a filter and the
   strategy space opens. It is the first of the M1 open decisions.
2. **Unit size against the market.** A fleet that is pivotal (a larger share of
   import capability, or a smaller emergency segment) can move the LMP; the
   market-power channel then becomes systematic.
3. **A second market.** Day-ahead only means no deviation settlement and no
   ancillary revenue, both of which are where real storage quote strategy lives.
4. **Degradation and inventory valuation.** These set the truthful point itself;
   moving them moves the optimum but does not create a quote spread around it.

## Reporting consequence

Any `delta` reported in this regime must be printed beside the noise scale. A
day-level delta of a few CNY, and a round-level mean below roughly `±30` CNY/day,
is inside the spread of a declaration that ignores every price signal. The
honest claim the protocol supports today is not "assisted bidding earns more";
it is "the learned policy reaches the optimal declaration without destroying
value on the way" — which is what candidate 009 does and what candidates 006 to
008 did not.
