# V8 Jiangsu independent-storage day-ahead market rule-adaptation audit

Date: 2026-12-09. Audit id: `V8-JS-DAM-2026-12-09`.
Object: every storage unit in the project, treated uniformly as a grid-side
independent new-type storage station, and whether the active V8 model
(`V8_candidate_008`, config hash `fb77ed15`) reproduces Jiangsu's rule for such
a station in the day-ahead energy market: subject identity, declaration,
centralised clearing, physical constraints, and settlement.

Read-only. No clearing rule, settlement module, actor, critic, replay buffer,
candidate manifest, run artifact or historical result was modified. The only
new files are this directory. No training was started. No finding was fixed.

## 0. How to read the tables

Two vocabularies are carried in every table and must be read together.

- `verdict` is one of the five permitted categories: `RULE_MATCH`,
  `SCIENTIFIC_SIMPLIFICATION`, `PARAMETER_NEEDS_CALIBRATION`,
  `NEEDS_CORRECTION`, `UNVERIFIED`. It describes the **relation between the
  code and the cited rule text**.
- `status` is the reporting vocabulary: `PASS`, `FAIL`, `NOT_TESTED`,
  `INFERRED`, `BLOCKED`. It describes **the evidence behind the row**.
- `evidence_level` describes **the strength of the cited text itself**:
  `OFFICIAL_PRIMARY`, `OFFICIAL_SECONDARY`, `LOCAL_EXTRACTION_UNVERIFIED`,
  `PROJECT_ASSUMPTION`.

A row can therefore read `RULE_MATCH` / `PASS` / `LOCAL_EXTRACTION_UNVERIFIED`:
the code does what the cited text says, the code reading is verified, and the
cited text is a local extraction whose download chain is not verified. That
combination is the default state of most storage rules in this audit and is the
single largest limitation on every conclusion below.

## 1. Rule evidence base and its provenance

| Source | Document | Issuer | Version / number | Publish | Evidence level |
| --- | --- | --- | --- | --- | --- |
| S1 | 江苏省电力现货市场运营规则 | 江苏省发展改革委（与江苏能源监管办） | V1.0 | not stated | `OFFICIAL_PRIMARY`, full text, 140 pp |
| S1T | 同上（试行） | 同上 | 试行 | not stated | `OFFICIAL_PRIMARY`, 146 pp |
| S3 | 关于开展2026年电力市场交易工作的通知 | 省发改委 / 江苏能源监管办 | 苏发改能源发〔2025〕1141号 | 2025-12-03 | `OFFICIAL_PRIMARY` |
| S4 | 运营规则 V2.1 要求 | 江苏电力交易中心（转发稿） | V2.1 | 2025-08-26 | `OFFICIAL_SECONDARY`, original not obtained |
| S5 | 明确现货市场经营范畴的函 | 省发改委（交易中心转发） | 苏发改能源函〔2025〕407号 | 2025-12-31 | `OFFICIAL_SECONDARY`, original not obtained |
| S5B | 独立储能发展政策 | 省发改委 | 苏发改能源发〔2023〕775号 | 2023-07-19 | `OFFICIAL_SECONDARY`, original not obtained |
| S7 | 江苏省电力现货市场运营规则.pdf | not stated | V2.2 | not stated | `LOCAL_EXTRACTION_UNVERIFIED` |
| S6 | trade press | — | — | — | `TRADE_PRESS`, leads only |

**The provenance problem, stated plainly.** Every specific storage number used
by V8 — the `[0, 1500]` bid band, the `[200, 1500]` settlement node band, the
`[234.6, 547.4]` secondary band, the 25% floor, the 30-minute minimum run, the
3-transition and 2-cycle caps — comes from S7, a local PDF at
`D:\QQ\江苏省电力现货市场运营规则.pdf` (141 pp, sha256
`7a140b…ccc85`) whose download chain is not established. `11_OPEN_ISSUES.md`
I-12 records that the V2.1 and V2.2 originals were never obtained, and M2
records that the authenticity chain is weaker than a first-party copy. S4 and
S5 corroborate the band values only in secondary transcription.

Consequences, applied throughout:

1. No row resting on S7 alone may be described as an official Jiangsu rule.
2. The three-year separation the task requires is respected: V1.0 (official
   primary) is used for market structure and timing; V2.1/V2.2 (secondary or
   unverified) is used for storage-specific rules; nothing from the 2021–2022
   historical experiment is presented as current.
3. Where a storage-specific question has no text at all in V1.0, S4 or S5, the
   row is `UNVERIFIED` or `BLOCKED`, not inferred.

## 2. A — subject identity

`src/local_da_days.py` declares `STORAGE_BUSES = (9, 14, 17, 27)`; each unit is
`StorageUnit` with 0.4 MW / 1.6 MWh, eta 0.92 on both legs, SOC window
[0.1, 0.9], initial 0.5, wear 100 CNY/MWh (`src/local_da_contracts.py`).

- V1.0 does not admit storage to the day-ahead energy market at all. Its
  participant list is 发电企业、一类用户、售电公司、独立辅助服务提供者 (第十条),
  and the day-ahead declarants are 发电机组、一类用户和售电公司 (第七十一条);
  储能 appears only in the ancillary-service chapter (`[P]`, M1 §2.1).
- S5 adds 电网侧储能 to the participant scope and states 电网侧储能以场站为单位
  报量报价参与现货市场, voluntary entry with no exit (`[S]`).
- S3 (2026 trading notice) allows independent storage to register and take part
  "按有关政策" — an admission to a process, not a day-ahead declaration rule
  (`[P]`).

Findings:

| Item | Verdict | Basis |
| --- | --- | --- |
| Subject type is storage as an independent station | `UNVERIFIED` | V1.0 excludes it; inclusion rests on S5, a secondary transcription |
| Station-level (not unit-level) declaration granularity | `NEEDS_CORRECTION` | Four 0.4 MW units at four buses are not one station |
| 0.4 MW / 1.6 MWh ratings | `PARAMETER_NEEDS_CALIBRATION` | Project parameters; a real station is MW to tens of MW |
| Independent metering, direct connection, dispatchability | `SCIENTIFIC_SIMPLIFICATION` | The ledger separates storage from load by construction; no meter model |
| Ancillary-service participation | `SCIENTIFIC_SIMPLIFICATION` | Not modelled; a real station's revenue mix is materially different |
| Legal-person and asset eligibility | `UNVERIFIED` | A legal question this audit cannot answer |
| Exit from the 775 price mechanism | `SCIENTIFIC_SIMPLIFICATION` | Not modelled; the outside option is removed |

The project must not write "independent storage is eligible for the Jiangsu
day-ahead market". The defensible statement is: four storage units are modelled
as price-taking participants under a declared assumption, and the station-level
rule is approximated by four unit-level declarations.

## 3. B — declaration

| Item | Verdict | Evidence |
| --- | --- | --- |
| 96 fifteen-minute periods | `RULE_MATCH` | `T=96`; all three probe days cleared on 96 periods |
| Price band `[0, 1500]` | `RULE_MATCH` (S7 provenance unverified) | `CLEARING_BID_BAND_CNY_MWH`; corroborated by S4 |
| Charge/discharge direction exclusivity | `RULE_MATCH` | binary disjunction; measured simultaneous MW = 0.0 on every unit-day |
| Single segment per leg | `SCIENTIFIC_SIMPLIFICATION` | valid subset of N≤10, cannot express a curve |
| First segment end ≥ 25% rated | `NEEDS_CORRECTION` | quantity may be declared in (0, 0.1) MW |
| Segment step ≥ 0.1 MW | `NEEDS_CORRECTION` | continuous quantity |
| `min(discharge) > max(charge)` | `NEEDS_CORRECTION` | truthful `(0, 0.4, 0, 0.4)` fails; the check is skipped unless both prices > 0 |
| One declaration per day, by D-1 10:30 | `NEEDS_CORRECTION` | the environment re-declares every 4 periods, 24 times per day |
| Day-end SOC equals initial SOC | `NEEDS_CORRECTION` | `terminal_soc_equal = False`; measured terminal SOC 0.1 against initial 0.5 |
| Daily published declaration band | `UNVERIFIED` / `BLOCKED` | no published daily band series exists here; fixed annex values used |

The declaration-frequency item is the largest time-structure divergence and the
most expensive to fix: a single D-1 declaration followed by a held schedule is
a different protocol, not a tuning change. It is recorded as a finding only.

The ordering item has a subtler defect: the annex text (S7 附件6 储能注 3)
requires `放电最低报价高于充电最高报价`, while the body (第五十四条) requires only
that each curve be monotone with output. The two texts conflict, and V8 follows
neither at its truthful point: `quote_curve_legal` in `da_quote_map_v8.py` and
`legal_quote_order` in `local_da_settlement_v8.py` both apply the ordering only
when both prices are strictly positive, so `(0, 0, 0, 0.4)` is accepted. On all
three probe days `truthful_min_discharge_gt_max_charge` is `False` for all four
units.

## 4. C — centralised clearing

The engine is an exact complementary MIP with a binary charge/discharge
disjunction, a SOCP/LinDistFlow network relaxation, a second solve with the
directions fixed to price the day, and an active-balance dual divided by `dt` as
the node price (`src/local_da_clearing.py`). Relative to a provincial SCUC/SCED:

Matched: nodal energy balance, storage power/energy/SOC/efficiency recursion,
exclusivity, unit price-in-MW declaration, and the separation of settlement
price from cleared dispatch (the floor, the unified price and the secondary
limit are applied after clearing and never re-solve it).

Simplified, and declared: no conventional units, no unit commitment, no
reserves, no interprovincial trade, no East China ancillary service, inelastic
load, perfect forecast, IEEE 33-bus distribution feeder instead of the
provincial transmission network, a distribution nodal dual instead of a
provincial node price, an exogenous gateway price with a 3.0 MW import limit,
a 1.0 MW emergency tranche at +250 CNY/MWh and a 2.5 MW export limit.

Two clearing-objective defects, both `NEEDS_CORRECTION`:

1. **Wear inside the market objective.** The objective contains
   `dt*((discharge_price + 100)*dis + (100 - charge_price)*ch)`. The operator
   prices a 100 CNY/MWh wear cost the participant never declared. It suppresses
   cycling relative to the rule's merit order. Defensible as a proxy for a
   wear-aware bid, but it is a project term inside the market model and must be
   labelled as one.
2. **Missing operating constraints.** The 25%–100% power band (附件2(13)), the
   30-minute minimum continuous charge/discharge (附件2(15)) and the
   3-transition / 2-cycle caps (附件2(16)) are absent. Measured: 15–45 direction
   changes per unit-day against a cap of 3, and positive legs below 0.1 MW on
   all three probe days. Cycles measured 0.18–1.32, inside the cap of 2, but
   nothing enforces it.

## 5. D — day-ahead to real-time linkage

There is no real-time market, no RT re-optimisation, no deviation settlement and
no separate dispatch security check. Two things that must not be conflated:

- `local_da_accounting.physical_audit` — an exact feasibility check on the
  cleared dispatch, catching SOCP relaxation error.
- `local_da_accounting.ac_replay` — a nonlinear radial current sweep on the
  cleared injections, catching a case where the relaxed operating point is not
  physically valid.

Both are **feasibility checks on a day-ahead result**. Neither is a real-time
market clearing, and neither produces an RT price. Every report that mentions
`ac_replay` must say so; `M11_no_storage_probe.json` is the case where the
distinction matters (objective 20,998.48 CNY, cone gap 0.268 MW², AC minimum
voltage 0.9286 pu, below the declared 0.93 band).

A day-ahead-only model is defensible for the mode where a storage station stays
out of RT clearing and follows its DA plan after a security check. The security
check and the deviation charge are both absent, so the model covers the first
half of that mode and neither half of the rest.

## 6. E — settlement and revenue

`src/local_da_settlement_v8.py` implements, in order: clamp the raw dual to
`[200, 1500]`; build a generation-weighted unified settlement price from PV21,
PV23 and WIND30; apply the `[234.6, 547.4]` secondary limit by rolling extreme
replacement; scale the affected periods' node prices by adjusted/original.
Storage settles at its bus's post-processed node price, load at the unified
price, the gateway at the exogenous external price. The structures match the
S7 text (provenance caveat applies); the dispatch is never re-solved.

Economic layers, and the labels each needs:

- `net_cash_cny` — formal market cash.
- `unit_cash` — cash − degradation + inventory. **This is not market revenue and
  must never be called it.** The training reward is this quantity divided by 100.
- Inventory is `(E_end − E_0) × last external price`, charged once at the last
  block. It is an economic valuation, not a cash receipt, and it is the reason a
  free terminal SOC does not create a second accounting of the same MWh.

Double counting: none measured. The ledger identity `cash − degradation +
inventory = reward` holds with maximum error 2.3e-13 over 40 cleared unit rows
(M11), with degradation once and inventory once.

What the floor does to storage, measured (static 96-period window, truthful
quote, no learning):

| Load day | Price day | Fleet raw payoff | Fleet settled payoff | Charge MWh below floor |
| --- | --- | --- | --- | --- |
| 2021-06-04 | 2025-06-02 | −211.33 | −220.29 | 0.10 of 0.10 |
| 2021-12-02 | 2025-12-01 | +176.84 | −515.50 | 4.63 of 4.63 |
| 2022-12-14 | 2025-12-21 | +26.39 | −1165.03 | 7.16 of 7.16 |

The mechanism: every charge landed at a raw node price of 28–110 CNY/MWh and
was settled at 200.0–203.1, so the purchase price rose 2–6× while every sale
was already above the floor and unchanged. On 2022-12-14 the secondary limit
also triggered upward — the 96-point mean before adjustment was 232.70, below
the 234.6 lower bound — so the floor and the secondary mechanism act together.

This does not contradict M11; M11 measures the rolling 24-window path
(2021-12-02 reward −342.88), and the static single clear reported here is a
different object (2021-12-02 settled fleet payoff −515.50). The rolling path
re-optimises 24 times and clears a different schedule.

## 7. F — consistency experiments

Scope: three library days cleared once as a static 96-period window at the
truthful quote, `clear_window_v8`, no training, no selection. Diagnostic only:
`diagnostic/probe_case.py`, outputs `diagnostic/case_*.json`, tabulated in
`rule_consistency_case_results.csv`.

| Case | Reason for choosing it | Result |
| --- | --- | --- |
| 2021-12-02 | the settlement-floor impact date in M11 | cleared, `SMOOTH_PASS`, physical audit and AC replay pass; 1881 node-periods lifted to the 200 floor; fleet payoff +176.84 → −515.50 |
| 2021-06-04 | ordinary day, near-flat arbitrage | cleared; raw node price 108.69–395.59; 33 node-periods below floor; fleet payoff −211.33 → −220.29 |
| 2022-12-14 | M11 physical-audit abort at block 8, plus the secondary limit | cleared statically; 1914 node-periods below floor; secondary triggered upward (mean 232.70 < 234.6); fleet payoff +26.39 → −1165.03 |

The 2022-12-14 contrast is a genuine finding, not a script error. Under the
rolling training path the day aborts at block 8 on a physical-audit failure
(M11); as a single static 96-period window the same load-and-price pair clears,
passes the physical audit and passes the AC replay. The failure is therefore a
property of the 24-window path (each window re-declares and re-optimises with a
16-period lookahead), not of the day. A day that is unqualified in training is
not evidence that the day cannot be cleared.

Physical-constraint measurements on the same three days are in
`ess_physical_constraint_audit.csv`. Summary: exclusivity holds everywhere;
terminal SOC is 0.1 for all four units on all three days against an initial 0.5;
direction changes run 4–8, 15–30 and 31–45; cycles run 0.18–0.24, 0.83–0.86 and
1.04–1.32.

## 8. Answers to the five questions

**1. Which mechanisms already conform to the Jiangsu independent-storage
day-ahead rules?**

`PASS` with the S7 provenance caveat: the 96-period structure; the `[0, 1500]`
bid band; per-leg quantity-price declaration in MW; charge/discharge
exclusivity; the SOC recursion with charging and discharging efficiency; the
node-price settlement object for storage and the unified-price object for load;
the `[200, 1500]` node clamp and the `[234.6, 547.4]` secondary limit, both
applied to the settlement series only, never to dispatch; the rolling-extreme
replacement and the proportional nodal adjustment; and the separation of a
clearing objective from a participant payoff.

**2. Which are reasonable scientific simplifications?**

`SCIENTIFIC_SIMPLIFICATION`, all declared and all defensible for a
distribution-level research market: a single segment per leg instead of up to
ten; no conventional units or unit commitment; no reserves, interprovincial
trade or ancillary services; inelastic load and perfect forecast; the IEEE 33-bus
feeder and its nodal dual standing in for the provincial network and node price;
an exogenous gateway price with project limits; storage excluded from the
unified-price weights (measured sensitivity ≤0.7 CNY/MWh); free terminal SOC
valued by an inventory term; no 775 mechanism outside option; a day-ahead-only
design for the follow-the-plan mode.

**3. Which parameters need calibration?**

`PARAMETER_NEEDS_CALIBRATION`: 0.4 MW rated power and 1.6 MWh energy; 0.92
one-way efficiency; the 0.1–0.9 SOC window; the 0.5 initial SOC; the 100
CNY/MWh wear cost; the 250 CNY/MWh emergency premium; the 3.0 / 1.0 / 2.5 MW
gateway limits; the 0.93–1.07 pu voltage band. None is a Jiangsu market
quantity; all were chosen for the research design and none is calibrated
against a real station or a published Jiangsu figure.

**4. Which settings are confirmed inappropriate and need modification?**

`NEEDS_CORRECTION`, each measured, none changed:

1. Declaration frequency — 24 re-declarations per day against one D-1
   declaration.
2. Station granularity — four independent unit bids against a station-level
   declaration.
3. Missing 25% minimum operating power — positive legs below 0.1 MW on every
   probe day.
4. Missing 30-minute minimum continuous charge/discharge.
5. Missing 3-transition and 2-cycle caps — 15–45 direction changes measured.
6. Day-end SOC free against a rule that pins it to the initial value.
7. Truthful quote violates `min(discharge) > max(charge)`, and the legality
   check skips the comparison when a price is zero.
8. Declared quantity may end below 25% of rated, breaking the first-segment
   endpoint rule; no 0.1 MW step quantisation.
9. Wear cost inside the market objective — the operator prices a cost the
   participant did not declare.

**5. Which issues cannot be judged for lack of formal rules or code evidence?**

`UNVERIFIED` / `BLOCKED`:

- Whether storage is eligible at all. V1.0 excludes it; only a secondary
  transcription includes it.
- Whether the `[200, 1500]` node band, the `[234.6, 547.4]` secondary band and
  the annex operating constraints are current Jiangsu rules, given the
  unverified provenance of S7.
- The daily published declaration and settlement bands (S7 第四十一条(六),
  第一百七十六条): no series exists in this project, so fixed annex values are
  used.
- Whether quantity withholding below rated power is permitted, and whether the
  annex ordering or the body monotonicity governs.
- Whether the emergency import premium is rule-required; it cannot move storage
  cash (M11), and the ledger insertion point is known.
- The legal-person and asset eligibility of any physical unit.

## 9. Recommended changes, all pending approval

Written as recommendations only. Any of the first five is a protocol change and
therefore a new candidate id with a new frozen manifest, not an edit in place.
The order is by cost, cheapest first.

1. Label the wear term in the clearing objective as a project term, and label
   `unit_cash`'s payoff as an economic evaluation rather than market revenue.
   Documentation only.
2. Move the truthful reference point to a strictly positive spread so the annex
   ordering holds at truth, and make the legality check reject a zero-priced
   pair instead of skipping it. Touches `rl_spec_direct` and `da_quote_map_v8`.
3. Add the 25% lower operating band and 0.1 MW quantity quantisation.
4. Add the minimum-run and transition/cycle caps as explicit constraints.
5. Replace 24 re-declarations with one day-ahead declaration held for the
   session.
6. Pin terminal SOC to the initial value, or document the modelled market as one
   without a day-end target.

None of these has been applied. Item 2 through 6 change the action interface or
the clearing model and would invalidate the current v8 pins.

## 10. Files

| File | Content |
| --- | --- |
| `V8_Jiangsu_Independent_Storage_DAM_Audit.md` | this report |
| `Jiangsu_Rule_Source_Register.csv` | 9 sources with issuer, version, dates, evidence level, provenance status |
| `independent_storage_eligibility_audit.csv` | 15 subject-identity items |
| `independent_storage_bid_rule_audit.csv` | 18 declaration items |
| `dam_mip_rule_mapping.csv` | 24 clearing elements |
| `ess_physical_constraint_audit.csv` | 15 physical constraints with measured values |
| `settlement_rule_mapping.csv` | 22 settlement items |
| `price_parameter_provenance.csv` | 25 parameters with origin and evidence level |
| `rule_consistency_case_results.csv` | 3 days, 12 unit rows, 3 fleet rows |
| `V8_Jiangsu_Independent_Storage_DAM_Acceptance.json` | check list, counts, blocked and untested items |
| `diagnostic/probe_case.py` | read-only static-window probe; writes only its own JSON |
| `diagnostic/case_*.json` | raw probe output |
| `diagnostic/build_tables_*.py`, `diagnostic/normalize.py` | table builders; write only this directory |

Stop condition met: rule evidence collected, code mapped, small consistency
experiment run, and no model, training run or candidate touched.
