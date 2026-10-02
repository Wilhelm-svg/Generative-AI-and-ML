<#
  One command that runs the whole gate for this service and writes a single
  readable report.

  Added because this service was the only one of the five whose answer to "is it
  green right now" took six separate commands. The decision system has
  verify.ps1 and the multimodal service has gate.sh; relying on CI plus manual
  npm invocations here meant the published figures could only be confirmed by
  someone remembering all six and reading six outputs.

  Also because this host makes the pieces awkward to run by hand: the PowerShell
  execution policy blocks npm.ps1 (so every call goes through npm.cmd) and
  stderr from a native command surfaces as a NativeCommandError that buries the
  real output.

  Each stage records its exit code and the run continues, so one failure does
  not hide the results behind it.

      powershell -ExecutionPolicy Bypass -File ai-automation-system\verify.ps1

  Stages needing a live dependency are SKIPPED with a reason rather than failed,
  so a green report never silently means "most of it did not run". The
  evaluation stage is opt-in via -WithEvaluation because it makes real model
  calls, costs money, and paces itself over roughly six minutes to stay inside
  Groq's free-tier token budget.
#>
param(
  [switch]$WithEvaluation
)

$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$root = Split-Path $here -Parent
$report = Join-Path $here "verify-report.txt"

Set-Content -Path $report -Value "VERIFY ai-automation-system  $(Get-Date -Format 'u')" -Encoding utf8

# Write-Host, not Write-Output. Write-Output puts the string on the pipeline and
# a PowerShell function returns everything left on its pipeline, so the stage
# helper would return an array of its own log lines with the exit code appended
# and every stage would compare unequal to 0. A report that cannot say "passed"
# is worse than no report.
function Add-Line($text) {
  # Console first, file second. An editor holding verify-report.txt open locks
  # the stream on Windows and `Add-Content` throws "Stream was not readable" —
  # which, when it happens during the summary, leaves a report recording every
  # stage and no verdict. The console copy is authoritative, so a failed append
  # is degraded output rather than a failed verification.
  Write-Host $text
  try {
    Add-Content -Path $report -Value $text -Encoding utf8 -ErrorAction Stop
  } catch {
    if (-not $script:reportWriteFailed) {
      $script:reportWriteFailed = $true
      Write-Host "  [verify] cannot append to $report ($($_.Exception.Message.Trim()))."
      Write-Host "  [verify] the console output above is complete; the file is not."
    }
  }
}

function Invoke-Stage($name, $scriptBlock) {
  Add-Line ""
  Add-Line "=== $name ==="
  $output = & $scriptBlock 2>&1 | Out-String
  $code = $LASTEXITCODE
  $lines = ($output -split "`r?`n") | Where-Object { $_.Trim() -ne "" }
  $tail = if ($code -eq 0) { $lines | Select-Object -Last 8 } else { $lines | Select-Object -Last 45 }
  foreach ($line in $tail) { Add-Line "  $line" }
  Add-Line "$name rc=$code"
  # Cast, so a null $LASTEXITCODE from a stage that never launched cannot be
  # mistaken for success by the `-ne 0` comparison in the summary.
  return [int]$code
}

$results = [ordered]@{}

Push-Location $root
try {
  $results["LINT"] = Invoke-Stage "LINT" { npm.cmd run lint --workspace=ai-automation-system }
  $results["FORMAT"] = Invoke-Stage "FORMAT" { npm.cmd run format:check --workspace=ai-automation-system }
  $results["TYPECHECK"] = Invoke-Stage "TYPECHECK" { npm.cmd run typecheck --workspace=ai-automation-system }
  $results["BUILD"] = Invoke-Stage "BUILD" { npm.cmd run build --workspace=ai-automation-system }

  # Removed first: vitest refuses to start if another process holds the reports
  # directory, and a stale lock from a killed run is not a code failure.
  Remove-Item -Recurse -Force (Join-Path $here "coverage") -ErrorAction SilentlyContinue
  $results["COVERAGE"] = Invoke-Stage "COVERAGE" { npm.cmd run coverage --workspace=ai-automation-system }

  # Integration needs real Postgres and the shipped schema. Probed rather than
  # assumed, so the report distinguishes "failed" from "never ran" — this is the
  # layer that caught every statement in this service being written against
  # columns that do not exist, so a silent skip here is the expensive kind.
  $dbUp = $false
  try {
    $probe = docker exec ai-platform-postgres pg_isready -U ai -d ai_platform 2>&1 | Out-String
    $dbUp = $probe -match "accepting connections"
  } catch { $dbUp = $false }

  if ($dbUp) {
    $env:DATABASE_URL = "postgresql://ai:ai_secret@localhost:5432/ai_platform"
    $env:JWT_SECRET = "verify-secret"
    $results["INTEGRATION"] = Invoke-Stage "INTEGRATION" { npm.cmd run test:integration --workspace=ai-automation-system }
  } else {
    Add-Line ""
    Add-Line "=== INTEGRATION ==="
    Add-Line "  SKIPPED: postgres is not reachable."
    Add-Line "  Start it with: docker compose up -d postgres redis"
    $results["INTEGRATION"] = "skipped"
  }

  # Smoke needs the built container, Postgres, Redis and a real model key. It is
  # the only layer that exercises the asynchronous path end to end: submit,
  # enqueue, claim, extract, verify, persist, read back.
  $serviceUp = $false
  try {
    $health = Invoke-WebRequest -Uri "http://127.0.0.1:4001/health" -TimeoutSec 3 -UseBasicParsing
    $serviceUp = $health.StatusCode -eq 200
  } catch { $serviceUp = $false }

  if ($serviceUp) {
    $results["SMOKE"] = Invoke-Stage "SMOKE" { npm.cmd run smoke --workspace=ai-automation-system }
  } else {
    Add-Line ""
    Add-Line "=== SMOKE ==="
    Add-Line "  SKIPPED: nothing is serving http://127.0.0.1:4001/health."
    Add-Line "  Start it with: docker compose up -d --build postgres redis ai-automation-system"
    $results["SMOKE"] = "skipped"
  }

  # Opt-in. Real model calls, real money, and about six minutes of deliberate
  # pacing: at the original 400ms between submissions the run exhausted Groq's
  # per-minute token quota partway through and the resulting 429s were scored as
  # wrong amounts, so the headline accuracy was partly a measurement of the
  # quota.
  if ($WithEvaluation) {
    if ($serviceUp) {
      $results["EVALUATE"] = Invoke-Stage "EVALUATE" { npm.cmd run evaluate --workspace=ai-automation-system }
    } else {
      Add-Line ""
      Add-Line "=== EVALUATE ==="
      Add-Line "  SKIPPED: the service is not running, and this harness needs a live instance."
      $results["EVALUATE"] = "skipped"
    }
  } else {
    Add-Line ""
    Add-Line "=== EVALUATE ==="
    Add-Line "  NOT REQUESTED: pass -WithEvaluation to run it (real model calls, ~6 minutes)."
    $results["EVALUATE"] = "skipped"
  }
}
finally {
  Pop-Location
}

Add-Line ""
Add-Line "================ SUMMARY ================"
foreach ($key in $results.Keys) { Add-Line ("{0,-12} {1}" -f $key, $results[$key]) }

$failed = @($results.Keys | Where-Object { $results[$_] -ne 0 -and $results[$_] -ne "skipped" })
$skipped = @($results.Keys | Where-Object { $results[$_] -eq "skipped" })
Add-Line ""
if ($failed.Count -gt 0) {
  Add-Line "RESULT: FAILED -> $($failed -join ', ')"
} elseif ($skipped.Count -gt 0) {
  Add-Line "RESULT: PASSED, but these did not run -> $($skipped -join ', ')"
} else {
  Add-Line "RESULT: ALL PASSED"
}
Add-Line "Report: $report"
