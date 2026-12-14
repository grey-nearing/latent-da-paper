#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproduction of every table, figure, statistical test, and
# prose number on the strict N = 4,499 (2019-2022) dataset.
#
# Environment variables:
#   DA_DATA_DIR    Released evaluation_metrics directory (default: ./data)
#   DA_OUTPUT_DIR  Output directory (default: ./outputs)
#   PYTHON         Python interpreter (default: python3)

PYTHON="${PYTHON:-python3}"

"$PYTHON" scripts/build_loyo_skill.py "$@"
"$PYTHON" scripts/make_tables.py "$@"
"$PYTHON" scripts/make_figures.py "$@"
