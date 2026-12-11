# M1E Diagnostic Implementation

## Boundaries and semantics

Only this M1E directory is writable by the experiment. M1D is frozen; production
code, training, replay, checkpoints and Test/Holiday/H2 sample access are excluded.
The loader checks membership in `near.train` before opening the selected load
and price arrays. Container hashes read file bytes for provenance, not held-out
sample arrays. No held-out entry is materialized for an experiment.

The prototype accepts four explicit 96-period bid curves per storage resource:
`charge_quantity`, `charge_price`, `discharge_quantity`, `discharge_price`.
Charge price is maximum willingness to pay and enters declared welfare positively.
Discharge supply price enters negatively. Legacy `(charge_price, discharge_price)`
tuples are rejected. Awarded quantities, not bid maxima, obey SOC recursion.

The five import-capacity cases are 4, 5, 6, 7 MW and unlimited. The main export
limit is the explicit 2.5 MW research assumption, with unlimited-export controls.
One signed net-exchange variable prevents independent simultaneous import/export.
Neither boundary is claimed to have verified equipment support.

There are 380 scenarios per day and network. Common offers, individual offers,
opposing two-unit coalitions, charging prices, directional quantity fractions,
external-price multipliers, offer ceilings and export controls are deterministic.
Repricing at alternate cycle rates and inventory bases uses the archived schedule.
All random seeds are fixed at zero; solver threads are limited to two.

The standard network keeps project load mapping. The legacy impedance and
reactive-compensation assumptions are isolated to the legacy network arm.
Only in-service lines with closed line switches are modeled. Histories with
`load_forecast == load_real` are diagnostic inputs, not a forecast-accuracy test.

## Artifacts and recovery

Each network/day has a JSON summary, ZIP archive and worker log. The ZIP stores
one compressed NPZ per successful solve, including price perturbations. Arrays
include bids, LMP, nodal served/unserved quantities, storage awards/SOC, squared
voltage, line P/Q/current and signed PCC power. Failed solves retain status and
reason; successful artifacts retain solver status 2 and a separate eligibility flag.
Baseline price perturbations retain one-sided derivatives and kink classifications.

A ZIP is validated and atomically installed before its daily summary is committed.
The summary is the completion marker. Resume verifies the run fingerprint, exact
scenario set, counts, required metrics, archive hash, member list and CRC. Config or
code changes require a separate run directory. Interrupted orphan files remain
on disk and cause resume to stop until explicitly moved aside. No automatic retry
or restart runs after an unexpected worker exit.

The parent runs one fresh worker at a time. Workers dispose the model; the parent
never accumulates day arrays. Per-worker limits are 2 GB soft solver memory,
120 seconds per solve and one hour per day. Daily resident-memory peaks are
compared within each network: later peaks must stay within 1.25 times the first
plus 128 MB. Runtime dependency versions and process path are frozen with inputs.

## Commands

Use Python with the versions recorded in `runtime_requirements.txt`. Keep bytecode
disabled when importing read-only production modules. These commands run from
the M1E directory; absolute paths work as well.

```text
python -B -m unittest discover -s prototype -p test_m1e_audit.py -v
python -B prototype/run_m1e_sweep.py --sample smoke
python -B prototype/make_m1e_tables.py --run evidence/smoke
python -B prototype/write_m1e_reports.py --run evidence/smoke
python -B _make_hash_manifest.py --run evidence/smoke
```

After a passing smoke gate, run 12 stratified train days with the smoke gate as
`--prerequisite`. After a passing 12-day gate and human authorization, full53 also
requires `--authorize-full`. `--prepare-only` freezes configuration and sample list
without solving. Existing runs require `--resume`; different runs never overwrite
one another. Both networks are tested during smoke even if one fails; failed smoke
results prohibit the 12-day expansion.

All six CSVs are written under the selected run's `tables/`, never pooled across
sample sizes. Full scalar surfaces include failures and review flags. Fleet
summaries use eligible pairs only and expose expected/observed/eligible day counts.
Blank break-even rates are intentional only for zero throughput. Missing required
successful-result fields fail validation. Incomplete coverage is explicit in the
table manifest and reports.

## Acceptance and scientific limits

Independent checks reconstruct P/Q balances, load service, SOC, voltage drops,
bid bounds, current/voltage limits and conic residuals. The tolerance is 1e-6 in
the corresponding units. Simultaneous charging/discharging is measured as
`max(min(charge, discharge))` in MW, not their product in MW squared.

Material conic slack, simultaneous operation or invalid dual prices marks a
scenario ineligible. No binary restrictions or artificial tie-breaking penalties
are added automatically. Prices use balance duals scaled by 0.25 hours and are
checked by active nodal demand perturbations of 1e-4 and 1e-5 MW at the slack and
four storage buses during peak import for each core baseline. Smooth-point
tolerance is max(0.1 CNY/MWh, 1 percent). Kinks retain both one-sided derivatives;
the dual must fall inside their tolerance-expanded interval.

No multi-day, market-power or physical-feasibility claim is made from failed or
missing evidence. Higher prices, higher private payoff and improved system welfare
are separate claims. M2 remains unapproved. M3 must distinguish one D-1 submission
from 96 delivery periods and cannot silently introduce rolling rebids.
