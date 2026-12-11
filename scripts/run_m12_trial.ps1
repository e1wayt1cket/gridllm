# M12 short trial: settlement_v1, fresh agent/critic/buffer, first 10 certified
# training days, 2 rounds, full 18-day validation. Not a formal launch.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python src/train_local_da_direct.py `
    --seed 101 `
    --exposures 2 `
    --min-rounds 1 `
    --max-rounds 2 `
    --early-stop-patience 1 `
    --run-id M12_trial_seed101b `
    --train-days 10 `
    --seconds 60
exit $LASTEXITCODE
