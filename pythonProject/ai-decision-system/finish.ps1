<#
  Rebuilds the service image against the newly generated engine.ts, waits for it
  to serve, then runs the full gate.

      powershell -ExecutionPolicy Bypass -File ai-decision-system\finish.ps1
#>
$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$root = Split-Path $here -Parent

Push-Location $root
Write-Host "Rebuilding ai-decision-system image..."
docker compose up -d --build postgres redis ai-decision-system
Pop-Location

Write-Host "Waiting for http://127.0.0.1:4000/health ..."
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
  Start-Sleep -Seconds 2
  try {
    if ((Invoke-WebRequest -Uri "http://127.0.0.1:4000/health" -TimeoutSec 3 -UseBasicParsing).StatusCode -eq 200) {
      $ready = $true
      break
    }
  } catch { }
}
if ($ready) {
  Write-Host "Service is up."
} else {
  Write-Host "Service did not come up; container logs:"
  docker logs ai-decision-system --tail 30
}

& powershell -ExecutionPolicy Bypass -File (Join-Path $here "verify.ps1")
