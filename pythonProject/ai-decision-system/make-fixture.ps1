# Generates tests/fixtures/holdout.json inside a container.
#
# There is no local Python on this machine (python/python3 resolve to the
# Windows Store alias stubs), so the fixture is produced in a throwaway
# container. Only pandas and scikit-learn are installed: train_model.py's
# gradient-boosting imports are deferred into the two functions that use them
# precisely so this stays a small install.
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$log = Join-Path $here "holdout-run.txt"

Write-Output "Generating holdout fixture..." | Tee-Object -FilePath $log

docker run --rm `
  -v "${here}:/src" `
  -w /src `
  python:3.11-slim `
  sh -c "pip install -q pandas scikit-learn && python scripts/export_holdout.py" 2>&1 |
  Tee-Object -FilePath $log -Append

$fixture = Join-Path $here "tests\fixtures\holdout.json"
if (Test-Path $fixture) {
  $size = [math]::Round((Get-Item $fixture).Length / 1KB)
  Write-Output "OK: fixture written, ${size} KB" | Tee-Object -FilePath $log -Append
} else {
  Write-Output "FAILED: no fixture produced" | Tee-Object -FilePath $log -Append
}
