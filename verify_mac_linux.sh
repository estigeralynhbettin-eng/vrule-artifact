#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -X utf8 verify_all.py
