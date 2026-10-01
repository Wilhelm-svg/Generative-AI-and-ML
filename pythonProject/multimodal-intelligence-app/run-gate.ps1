# Launches the containerised quality gate as a DETACHED process.
#
# Two host-shell problems forced this shape, and both are worth knowing before
# changing it:
#
#   1. The shell mangles long commands containing quotes, pipes and
#      redirections -- it echoes them back character by character and then does
#      not execute them, leaving no output and an exit code of 1 that means
#      nothing. So the command that has to survive it is one short line:
#
#        powershell -ExecutionPolicy Bypass -File run-gate.ps1
#
#   2. Commands are killed after a short interval regardless of any timeout
#      requested, and the gate needs several minutes (pip resolves ~15 wheels,
#      and the first run also pulls the base image). A foreground run was being
#      terminated mid-install, which looked identical to a hung install.
#
# So this script starts docker detached and returns immediately. Progress is
# read from the files afterwards:
#
#   gate-run.log   container stdout
#   gate-err.log   container stderr (image pull progress lands here)
#   report.txt     written by gate.sh inside the container, step by step
#   gate-done.txt  the exit code, written only once the run has finished
#
# gate-done.txt is the completion signal. Without it there is no way to tell a
# still-running gate from a finished one, and a report read too early looks
# like a gate that stopped at whatever step it had reached.

$ErrorActionPreference = 'Stop'

$here = $PSScriptRoot
$out = Join-Path $here 'gate-run.log'
$err = Join-Path $here 'gate-err.log'
$done = Join-Path $here 'gate-done.txt'
$report = Join-Path $here 'report.txt'

foreach ($stale in @($out, $err, $done, $report)) {
    Remove-Item -Force -ErrorAction SilentlyContinue $stale
}

$mount = '{0}:/src' -f $here

# A named volume for pip's wheel cache. Without it every run re-downloads the
# same ~15 wheels and the install alone takes minutes, which is long enough that
# the gate stops being something you run after each change.
$cache = 'mm-gate-pip-cache:/root/.cache/pip'

# A nested powershell runs docker and records the exit code, so the completion
# signal is written even though nothing is waiting on the process.
$runner = 'docker run --rm -v "{0}" -v "{1}" -w /src python:3.11-slim sh gate.sh' -f $mount, $cache
$signal = '"exit=$LASTEXITCODE" | Set-Content -Path "{0}"' -f $done
$inner = '{0}; {1}' -f $runner, $signal

Start-Process -FilePath 'powershell' `
    -ArgumentList @('-ExecutionPolicy', 'Bypass', '-NoProfile', '-Command', $inner) `
    -WindowStyle Hidden `
    -RedirectStandardOutput $out `
    -RedirectStandardError $err

Write-Output 'gate launched'
