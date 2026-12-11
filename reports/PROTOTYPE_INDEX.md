# Prototype and one-off script index

Prototype scripts live beside the phase report they produced. They are
reproduction evidence, not library code: none is imported by `src/`, and a
change to the phase's method does not require keeping them in sync. They are
kept in place so a report's numbers stay reproducible, and this index marks
them as one-off.

| directory | scripts | phase |
| --- | --- | --- |
| `reports/candidate_days_2026-11-16/prototype` | 5 | candidate-day library, first version |
| `reports/candidate_days_v3_2026-11-17/prototype` | 8 | candidate-day library v3 |
| `reports/candidate_days_v3_clearing_2026-11-17/prototype` | 11 | v3 library clearing qualification |
| `reports/load_selection_2026-11-13/prototype` | 9 | load-date screening |
| `reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/prototype` | 4 | M1-D market construction |
| `reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype` | 8 | M1-E robustness |
| `reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype` | 4 | M2 mechanism diagnosis |
| `reports/market_mechanism_audit/M3_bid_cap_sensitivity_2026-11-25/prototype` | 2 | M3 bid-cap sensitivity |
| `reports/multi_user_load_2026-11-13/prototype` | 4 | multi-user load revision |
| `reports/v8/prototype` | 13 | v8 design measurements (M4-M9) |

`tools/` holds 94 scripts. They fall into three groups:

- **pinned entry points**: listed by the live manifest's `source_sha256`;
- **audits and diagnostics**: the report that used each one cites it by name
  (`tools/audit_*`, `tools/diagnose_*`, `tools/measure_*`, `tools/check_*`);
- **run launchers and market tools**: `run_da_market.py`, `run_candidate_q050.py`,
  the `eval_*` and `check_direct_*` gates used by the current phase.

None of these is imported by `src/`; they are invoked as scripts with
`PYTHONPATH=src`.
