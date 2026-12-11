# Training readiness: v8 direct MATD3

Candidate `V8_candidate_003`, config hash `1e8b9f3b`, `protocol_version: 8`.

The machine checks and their evidence are in
`pretraining_validation_results.json`; the decision and the accepted risks are
in `reports/audit_remediation_2026-11-15/V8_GO_DIRECT.md`, and the re-freeze
that separates candidate 003 from it is
`reports/audit_remediation_2026-11-15/REFREEZE_V8.md`.

Authorised: `run_formal_training_v8.py --check` returns `GO_FORMAL_TRAINING`
with every check true, and `--seed 11 --dry-run` accepts the launch. No run
directory exists yet.

Not established: a direct-payoff critic that separates a small quote effect
from its own TD residual (M8 `FAIL`, accepted by D-015); settlement
qualification for quotes above 600 CNY/MWh; any profit-space claim.
