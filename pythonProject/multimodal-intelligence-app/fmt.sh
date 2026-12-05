#!/bin/sh
# Apply the formatting and the autofixable lint rules that gate.sh checks.
#
#   cd pythonProject/multimodal-intelligence-app
#   powershell -ExecutionPolicy Bypass -File run-fmt.ps1
#
# Separate from gate.sh on purpose. The gate must never rewrite the tree it is
# judging: a check that fixes what it finds always passes, which tells you
# nothing. This writes; gate.sh only reads.

report=/src/fmt-report.txt
: > "$report"

pip install --disable-pip-version-check --quiet --require-hashes -r requirements-ci.lock >/tmp/pip.log 2>&1
install_rc=$?
if [ "$install_rc" -ne 0 ]; then
  echo "install failed" | tee -a "$report"
  cat /tmp/pip.log | tee -a "$report"
  exit 1
fi

echo "=== RUFF --fix ===" | tee -a "$report"
ruff check --fix . 2>&1 | tee -a "$report"

echo "" | tee -a "$report"
echo "=== BLACK ===" | tee -a "$report"
black . 2>&1 | tee -a "$report"

echo "" | tee -a "$report"
echo "=== DONE ===" | tee -a "$report"
