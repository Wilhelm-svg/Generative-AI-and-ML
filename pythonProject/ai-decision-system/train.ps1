<#
  Runs the full training pipeline in a container and regenerates src/engine.ts.

      powershell -ExecutionPolicy Bypass -File ai-decision-system\train.ps1

  For a fast end-to-end check of the pipeline rather than a real retrain, cut
  the search budget — this reaches the export step in about a minute and
  produces a deliberately undertrained model:

      $env:OPTUNA_TRIALS_BASE=2; $env:OPTUNA_TRIALS_META=2
      powershell -ExecutionPolicy Bypass -File ai-decision-system\train.ps1

  A full run is 110 Optuna trials, each scored by 5-fold cross-validation, so
  roughly 550 model fits plus the final stack — 30 to 90 minutes depending on
  the host. Every trial reports as it completes, so a slow run is visibly
  distinguishable from a hung one.

  There is no local Python on this machine, hence the container; xgboost and
  lightgbm also need the system libgomp. Needs network access once, to fetch the
  source CSV.
#>
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$log = Join-Path $here "train-run.txt"

Write-Host "Logging to $log"
Write-Host ""

# Deliberately NOT piped through Tee-Object. Tee buffers, so the whole run
# appeared to hang in silence and then dumped at the end — which is how you get
# a healthy job killed. `docker run` writes straight to this console, and the
# transcript is captured separately.
Start-Transcript -Path $log -Force | Out-Null

# Only forward the budget overrides when they actually hold a value.
#
# Passing `-e VAR=$($env:VAR)` unconditionally sends `-e VAR=` when the variable
# is unset, which docker treats as "set to empty string" rather than "not set" —
# so the script saw a present-but-blank value. train_model.py now treats blank as
# absent too, but not sending it at all is the cleaner half of the fix.
$dockerArgs = @(
  "run", "--rm",
  "-e", "PYTHONUNBUFFERED=1",
  "-v", "${here}:/src",
  "-w", "/src"
)
foreach ($name in @("OPTUNA_TRIALS_BASE", "OPTUNA_TRIALS_META")) {
  $value = [Environment]::GetEnvironmentVariable($name)
  if ($value) {
    Write-Host "Budget override: $name=$value"
    $dockerArgs += @("-e", "$name=$value")
  }
}
$dockerArgs += @(
  "python:3.11-slim",
  "sh", "-c",
  "apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null 2>&1 && pip install -q -r requirements.txt && python -u train_model.py"
)

& docker @dockerArgs

$code = $LASTEXITCODE
Write-Host ""
if ($code -eq 0) {
  Write-Host 'TRAINING OK - src/engine.ts regenerated.'
  Write-Host 'The model version has changed, so re-export the holdout, then verify:'
  Write-Host '  powershell -ExecutionPolicy Bypass -File ai-decision-system\make-fixture.ps1'
  Write-Host '  powershell -ExecutionPolicy Bypass -File ai-decision-system\verify.ps1'
} else {
  Write-Host "TRAINING FAILED (exit $code) - src/engine.ts left untouched."
}

Stop-Transcript | Out-Null
