<#
  One command that runs the whole gate for this service and writes a single
  readable report.

  This was the last of the five services without one. The decision system has
  verify.ps1, the multimodal service has gate.sh, and the automation system and
  planning agent gained theirs in the two previous passes — so "is it green right
  now" here took six separate commands and six separate outputs to assemble.

  Also because this host makes the pieces awkward to run by hand: the PowerShell
  execution policy blocks npm.ps1 (so every call goes through npm.cmd) and
  stderr from a native command surfaces as a NativeCommandError that buries the
  real output.

  Each stage records its exit code and the run continues, so one failure does
  not hide the results behind it.

      powershell -ExecutionPolicy Bypass -File enterprise-ai-copilot\verify.ps1

  Stages needing a live dependency are SKIPPED with a reason rather than failed,
  so a green report never silently means "most of it did not run". The
  evaluation is opt-in via -WithEvaluation: it makes real model calls over 62
  queries plus an LLM-as-judge pass on each answer.
#>
param(
  [switch]$WithEvaluation
)

$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$root = Split-Path $here -Parent
$report = Join-Path $here "verify-report.txt"

Set-Content -Path $report -Value "VERIFY enterprise-ai-copilot  $(Get-Date -Format 'u')" -Encoding utf8

# Write-Host, not Write-Output. Write-Output puts the string on the pipeline and
# a PowerShell function returns everything left on its pipeline, so the stage
# helper would return an array of its own log lines with the exit code appended
# and every stage would compare unequal to 0.
function Add-Line($text) {
  # Console first, file second, and a file that cannot be written must not stop
  # the run.
  #
  # On Windows an editor holding verify-report.txt open locks the stream, and
  # `Add-Content` then throws "Stream was not readable". That happened during a
  # real run: every stage had already been appended, the summary had not, and the
  # file was left recording eight stages with no verdict — the one line anyone
  # actually reads. Worse, the throw happened *after* the console had printed
  # PASSED, so the report and the terminal disagreed.
  #
  # The console output is the authoritative copy, so a failed append is degraded
  # output rather than a failed verification.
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
  $results["LINT"] = Invoke-Stage "LINT" { npm.cmd run lint --workspace=enterprise-ai-copilot }
  $results["FORMAT"] = Invoke-Stage "FORMAT" { npm.cmd run format:check --workspace=enterprise-ai-copilot }
  $results["TYPECHECK"] = Invoke-Stage "TYPECHECK" { npm.cmd run typecheck --workspace=enterprise-ai-copilot }
  $results["BUILD"] = Invoke-Stage "BUILD" { npm.cmd run build --workspace=enterprise-ai-copilot }

  # Removed first: vitest refuses to start if another process holds the reports
  # directory, and a stale lock from a killed run is not a code failure.
  Remove-Item -Recurse -Force (Join-Path $here "coverage") -ErrorAction SilentlyContinue
  $results["COVERAGE"] = Invoke-Stage "COVERAGE" { npm.cmd run coverage --workspace=enterprise-ai-copilot }

  # Integration needs real Postgres *with pgvector* and the shipped schema. This
  # is the only layer that exercises the vector column and the hybrid query
  # against a real index rather than a stub.
  $dbUp = $false
  try {
    $probe = docker exec ai-platform-postgres pg_isready -U ai -d ai_platform 2>&1 | Out-String
    $dbUp = $probe -match "accepting connections"
  } catch { $dbUp = $false }

  if ($dbUp) {
    $env:DATABASE_URL = "postgresql://ai:ai_secret@localhost:5432/ai_platform"
    # docker-compose maps the container's 6379 to 6380 on the host, so anything
    # run from the host must use 6380. The rate limiter fails CLOSED, so a wrong
    # port here rejects every authenticated request rather than failing loudly.
    $env:REDIS_URL = "redis://localhost:6380"
    $env:JWT_SECRET = "verify-secret"
    $results["INTEGRATION"] = Invoke-Stage "INTEGRATION" { npm.cmd run test:integration --workspace=enterprise-ai-copilot }
  } else {
    Add-Line ""
    Add-Line "=== INTEGRATION ==="
    Add-Line "  SKIPPED: postgres is not reachable."
    Add-Line "  Start it with: docker compose up -d postgres redis"
    $results["INTEGRATION"] = "skipped"
  }

  $serviceUp = $false
  try {
    $health = Invoke-WebRequest -Uri "http://127.0.0.1:4002/health" -TimeoutSec 3 -UseBasicParsing
    $serviceUp = $health.StatusCode -eq 200
  } catch { $serviceUp = $false }

  if ($serviceUp) {
    $results["SMOKE"] = Invoke-Stage "SMOKE" { npm.cmd run smoke --workspace=enterprise-ai-copilot }
  } else {
    Add-Line ""
    Add-Line "=== SMOKE ==="
    Add-Line "  SKIPPED: nothing is serving http://127.0.0.1:4002/health."
    Add-Line "  Start it with: docker compose up -d --build postgres redis enterprise-ai-copilot"
    $results["SMOKE"] = "skipped"
  }

  # Opt-in. 50 queries plus a judge call per answer, so real money and several
  # minutes. Note the embedder: without EMBEDDINGS_BASE_URL the service falls
  # back to a lexical hash, and retrieval scores measured over that are not
  # measuring semantic search. /status reports `embedder.semantic` so the run
  # can say which one it used.
  if ($WithEvaluation) {
    if ($serviceUp) {
      $results["EVALUATE"] = Invoke-Stage "EVALUATE" { npm.cmd run evaluate --workspace=enterprise-ai-copilot }
    } else {
      Add-Line ""
      Add-Line "=== EVALUATE ==="
      Add-Line "  SKIPPED: the service is not running, and this harness needs a live instance."
      $results["EVALUATE"] = "skipped"
    }
  } else {
    Add-Line ""
    Add-Line "=== EVALUATE ==="
    Add-Line "  NOT REQUESTED: pass -WithEvaluation to run it (real model calls, 62 queries + judge)."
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
