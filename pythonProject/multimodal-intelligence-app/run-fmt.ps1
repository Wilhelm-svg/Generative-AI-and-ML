# Applies formatting and autofixable lint rules in the container.
#
#   powershell -ExecutionPolicy Bypass -File run-fmt.ps1
#
# Detached for the same reason run-gate.ps1 is: the host shell kills long
# foreground commands and mangles long ones. Completion signal is fmt-done.txt.

$ErrorActionPreference = 'Stop'

$here = $PSScriptRoot
$out = Join-Path $here 'fmt-run.log'
$done = Join-Path $here 'fmt-done.txt'

foreach ($stale in @($out, $done)) {
    Remove-Item -Force -ErrorAction SilentlyContinue $stale
}

$mount = '{0}:/src' -f $here
$cache = 'mm-gate-pip-cache:/root/.cache/pip'

$runner = 'docker run --rm -v "{0}" -v "{1}" -w /src python:3.11-slim sh fmt.sh' -f $mount, $cache
$signal = '"exit=$LASTEXITCODE" | Set-Content -Path "{0}"' -f $done
$inner = '{0}; {1}' -f $runner, $signal

Start-Process -FilePath 'powershell' `
    -ArgumentList @('-ExecutionPolicy', 'Bypass', '-NoProfile', '-Command', $inner) `
    -WindowStyle Hidden `
    -RedirectStandardOutput $out `
    -RedirectStandardError (Join-Path $here 'fmt-err.log')

Write-Output 'formatter launched'
