# Runs the Project 4 evaluation harness against the live stack.
#
#   powershell -File run-eval.ps1
#   # then read eval-run.log and multimodal-intelligence-app/eval-report.md
#
# The harness runs in a throwaway container built from the service's own image,
# because that image already has every dependency the harness imports and this
# host has no Python. The service directory is mounted at /work, so the harness
# measures the source in this repository and writes its report back out here.
#
# It joins the compose network to reach the service and Postgres by name, and
# takes GROQ_API_KEY from .env via --env-file rather than having the key appear
# in a command line.

$ErrorActionPreference = 'Continue'

$root = $PSScriptRoot
$service = Join-Path $root 'multimodal-intelligence-app'
$log = Join-Path $root 'eval-run.log'
$done = Join-Path $root 'eval-done.txt'

Remove-Item -Force -ErrorAction SilentlyContinue $log, $done
Set-Location $root

$out = & docker run --rm `
    --network pythonproject_default `
    --env-file .env `
    -v "${service}:/work" `
    -w /work `
    -e BASE_URL=http://multimodal-intelligence-app:8000 `
    -e DATABASE_URL=postgresql://ai:ai_secret@postgres:5432/ai_platform `
    -e EVAL_REPORT=/work/eval-report.md `
    -e EVAL_DELAY_MS=2000 `
    pythonproject-multimodal-intelligence-app `
    python scripts/evaluate.py 2>&1

$code = $LASTEXITCODE
$out | Out-File -FilePath $log -Encoding utf8
Set-Content -Path $done -Value "exit=$code" -Encoding utf8
