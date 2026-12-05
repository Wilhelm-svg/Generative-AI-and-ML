# Generates tests/fixtures/holdout.json inside a container.
#
# There is no local Python on this machine (python/python3 resolve to the
# Windows Store alias stubs), so the fixture is produced in a throwaway
# container. Only pandas and scikit-learn are installed: train_model.py's
# gradient-boosting imports are deferred into the two functions that use them
# precisely so the import stays light. The install is the full hashed lock
# rather than an unpinned `pandas scikit-learn`: the split and the TotalCharges
# imputation must run under the same library versions that trained the model.
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$log = Join-Path $here "holdout-run.txt"
$image = "python:3.11-slim@sha256:e41613d42d4891e4930f79523f93f81bbc7632584ec65e36ab055f41a800b41e"

Write-Output "Generating holdout fixture..." | Tee-Object -FilePath $log

docker run --rm `
  -e PYTHONHASHSEED=0 `
  -e PIP_ROOT_USER_ACTION=ignore `
  -e PIP_DISABLE_PIP_VERSION_CHECK=1 `
  -v "${here}:/src" `
  -w /src `
  $image `
  sh -c "pip install -q --require-hashes -r requirements.txt && python scripts/export_holdout.py" 2>&1 |
  Tee-Object -FilePath $log -Append

$fixture = Join-Path $here "tests\fixtures\holdout.json"
if (Test-Path $fixture) {
  $size = [math]::Round((Get-Item $fixture).Length / 1KB)
  Write-Output "OK: fixture written, ${size} KB" | Tee-Object -FilePath $log -Append
} else {
  Write-Output "FAILED: no fixture produced" | Tee-Object -FilePath $log -Append
}
