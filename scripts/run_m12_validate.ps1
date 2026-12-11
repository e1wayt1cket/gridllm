# M12 Phase D validation: trained checkpoint against Truthful and fixed-375.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python tools/m12_validate.py `
    --checkpoint runs/M12_trial_seed101b/best `
    --days 18 `
    --seconds 60
exit $LASTEXITCODE
