#!/bin/sh
# Full quality gate for this service. Mirrors the CI job.
#
#   cd pythonProject/multimodal-intelligence-app
#   docker run --rm -v "$PWD:/src" -w /src python:3.11-slim sh gate.sh
#
# Three deliberate choices:
#
#   * It is a file, not an inline command. Quoting a multi-stage shell pipeline
#     through PowerShell -> cmd -> sh produces commands that silently do not run.
#   * It writes its report to ./report.txt as well as stdout, so the result
#     survives a host shell that drops output from native commands.
#   * Every step reports its own exit code rather than aborting the run, so one
#     failure does not hide the state of everything after it. The script still
#     exits non-zero at the end if anything failed.
#
# WHY THE STATUS FILE
#
# This script used to do `"$@" 2>&1 | tee -a "$report"` and then read `$?`.
# In a pipeline `$?` is the status of the *last* command, which is `tee` — and
# `tee` succeeds essentially always. So every step reported `rc=0`, including
# the mypy error and the failing test that were present the last time it ran,
# and the final line read DONE either way. `pipefail` would be the one-word fix
# but this runs under dash in python:3.11-slim, which does not support it, so
# the status crosses the pipe in a file instead.

report=/src/report.txt
: > "$report"

failures=""

log() {
  echo "$@" | tee -a "$report"
}

run() {
  label="$1"
  shift
  log ""
  log "=== $label ==="

  status_file=$(mktemp)
  # The command's own status is written inside the pipeline, where it is still
  # visible, and read back out afterwards.
  { "$@" 2>&1; echo "$?" >"$status_file"; } | tee -a "$report"
  rc=$(cat "$status_file")
  rm -f "$status_file"

  log "$label rc=$rc"
  if [ "$rc" -ne 0 ]; then
    failures="$failures $label"
  fi
}

log "=== INSTALL ==="
# No pipeline here, so no status to smuggle across one. pip writes to a file,
# its own status is read immediately, and the noise filter runs afterwards on
# the saved output. Filtering inline would hand back grep's status instead --
# and with --quiet producing no output, grep finds nothing and returns 1, so a
# successful install reported as a failure and the gate exited before running
# a single check.
pip install --disable-pip-version-check --quiet --require-hashes -r requirements-ci.lock >/tmp/pip.log 2>&1
install_rc=$?
grep -v 'Running pip as the' /tmp/pip.log | tee -a "$report"
log "install rc=$install_rc"
if [ "$install_rc" -ne 0 ]; then
  # Nothing downstream means anything if the dependencies are not there.
  log ""
  log "=== GATE FAILED: install ==="
  exit 1
fi

run "RUFF" ruff check .
# Not --quiet: that suppresses the "would reformat <file>" lines, so the step
# reported a bare rc=1 and the reader had to re-run black by hand to find out
# which file it meant.
run "BLACK" black --check .
run "MYPY" mypy app
run "MYPY-TESTS" mypy tests
# The evaluation harness is held to the same bar as the service. It imports the
# service's own modules and gates a build, so a type error in it is a type error
# in something that decides whether a release ships.
run "MYPY-SCRIPTS" mypy scripts
run "PYTEST" pytest -q --no-header --cov=app --cov-report=term-missing

# The coverage floor, enforced separately and on purpose.
#
# pytest-cov printed "FAIL Required test coverage of 85.0% not reached. Total
# coverage: 84.76%" and then exited 0. The floor in pyproject.toml was therefore
# decorative: it reported a shortfall in a passing build, which is the same
# nothing as the tee bug this script used to have.
#
# `coverage report` reads the same `fail_under` from pyproject.toml — so the
# threshold still lives in exactly one place — and its CLI contract is to exit
# non-zero when the total is below it.
run "COVERAGE" coverage report

log ""
if [ -n "$failures" ]; then
  log "=== GATE FAILED:$failures ==="
  exit 1
fi

log "=== GATE PASSED ==="
