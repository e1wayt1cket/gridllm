# Cycle-Cost Accounting Audit

Status: source/algebra conclusions only. Multi-day profitability is NOT_ESTABLISHED.

## Accounting objects

The existing production clearing and participant payoff use a throughput-based
expression, `rate * (charge_mwh + discharge_mwh)`. Its presence in a clearing
objective and in a private payoff does not itself establish two cash deductions
within one ledger. Whether private costs should enter clearing directly is a
market-design choice: this diagnostic uses declared bids in clearing and physical
degradation once in participant and system-resource accounting.

The relevant production symbols are `solve_socp_opf_batch` and
`_add_independent_storage` in `src/dispatch_socp.py`, and `_LedgerPayoff._ledger`
in `src/participant_payoff.py`. Production files remain unchanged.

## Units and conversion

For a closed energy cycle, SOC dynamics imply `C = D / (eta_ch * eta_dis)`.
Here C and D are grid-side charging and discharged MWh. The degradation cost
per delivered MWh is therefore:

`rate * (1 + 1 / (eta_ch * eta_dis))`.

With both efficiencies equal to 0.92, this is `2.18147448 * rate`, or
218.1474 CNY per delivered MWh at a throughput rate of 100 CNY/MWh.

`rate * (1 / eta_ch + 1 / eta_dis)` instead gives `2.17391304 * rate`
for these efficiencies. It is not the conversion per delivered MWh. The
historical handoff's formula and its numeric factor used different denominators.
M1D remains frozen; the correction is recorded here only.

An equivalent-full-cycle model cannot be declared identical without defining
its energy reference, cycle counter and cost per cycle. No new cycle-life
parameters or equivalent-cycle pricing are introduced in this audit.

## Break-even conditions and inventory

For a closed cycle at constant purchase and sale prices, the break-even test is
`sale_price - purchase_price / (eta_ch * eta_dis)
 > rate * (1 + 1 / (eta_ch * eta_dis))`.
The raw price spread alone does not account for energy lost in storage.

`net_cash / throughput` is labeled cash-only break-even throughput rate. When
terminal energy differs from initial energy, economic break-even rate is
`(net_cash + terminal_value_change) / throughput`, using one specified valuation
basis. Zero-throughput rates are undefined and explicitly null, never zero.

Main terminal value change is `external_last_price * (final_energy - initial_energy)`.
This uses the same external price on both stocks and across paired declarations.
Endogenous nodal-price valuations remain separate sensitivities. Liquidating
initial energy is not evidence of closed-cycle arbitrage profitability.

## Evidence discipline

| Claim | Status |
| --- | --- |
| Production paths use throughput accounting | SOURCE_CHECKED |
| Delivered-energy conversion above | ALGEBRA_CHECKED; regression test included |
| Multiple training days are profitable or unprofitable | NOT_ESTABLISHED without eligible archived multi-day evidence |
| Cost in the objective caused all observed zero actions | NOT_ESTABLISHED as a general causal conclusion |
| Removing the objective cost always preserves physical dispatch | NOT_ESTABLISHED; simultaneous operation and SOCP slack are explicit gates |
| A rate of 100 is a verified engineering degradation cost | NOT_ESTABLISHED; research assumption |

Sensitivity rates are 0, 50, 100 and 150 CNY/MWh of grid-side throughput.
These are post-settlement revaluations of archived dispatch. They do not establish
how new bids or learned strategies would respond to changing costs.
