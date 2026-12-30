#!/bin/bash
cd "$(dirname "$0")" || exit 1
echo "Running VRULE v1.0.0 zero-dependency verification on macOS..."
if command -v python3 >/dev/null 2>&1; then
  python3 -X utf8 verify_all.py
  STATUS=$?
else
  echo "python3 not found. Install Python 3 from https://www.python.org/downloads/ or via Homebrew (brew install python)."
  STATUS=1
fi
echo ""
read -r -p "Verification finished (exit code ${STATUS}). Press Enter to close..." _
exit "${STATUS}"
