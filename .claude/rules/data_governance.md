# Data governance

Applies to every dataset build, split, training run, evaluation and report.

## Split

- Frozen block sizes for v7 and v8: train 90, validation 18, test 18, holiday
  block 10. The older 53/11/11/5 split belongs to the historical protocols and
  is not the active split.
- The four blocks are disjoint by pair and by date.
- Test carries the legacy label `LEGACY_SEEN_TEST`; the holiday block is
  legacy-seen as well.
- Test and holiday data never enter training, replay, model selection or
  hyperparameter choice.
- The H2 price-date holdout is opened for price-date adaptation only:
  `h2_opened: true`, with 40 unpaired 2025 price dates. It is not used for a
  joint source-load generalisation claim. A manifest that declares a different
  count, or leaves `h2_opened` false, is a hard NO_GO.

## Leakage

- The observation must not contain a future realised price. The historical
  average (`avg_lmp_hist_norm` in older specs, `avg_lmp_bus_hist_norm` in
  v7 and v8) is history only; every price feature is normalised by the frozen
  `PRICE_REF_CNY_MWH`.
- `mv_value` is not an observation feature.
- Validation is not written to the replay buffer.

## Known limits that must be stated, not hidden

- Load and price are paired across years. The 2025 price series is the only
  source; there is no independent holdout.
- No result on these days supports an independent-generalisation claim.

## Files

- Data manifests, split files and holdout status are read-only once frozen.
- A new dataset version gets a new directory; existing manifests are never
  edited in place.

## Enforcement

- `src/training_contract.py` checks the split counts, disjointness, legacy
  label, H2 status and the test/holiday boundaries for v6;
  `src/training_contract_v7.py` does the same for v7 and v8.
- `src/run_formal_training_v8.py --check` reports `h2_declared` and the
  boundary flags for the active set. For protocol 7 and later the check
  requires `h2_opened: true` and `h2_price_dates_used: 40`; for older
  protocols it requires `h2_opened: false`. A mismatch is a hard NO_GO.
