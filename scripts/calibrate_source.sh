#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SOURCE="${1:?Usage: calibrate_source.sh gtav|synthia [extra arguments]}"
shift
PYTHON="${PYTHON:-python}"
exec "$PYTHON" tools/calibrate.py --checkpoint "runs/${SOURCE}/regularization/last.pth" \
  --manifest "data/${SOURCE}_calibration.json" \
  --output "runs/${SOURCE}/calibration_pcrs.json" --mode pcrs --acceptance .98 "$@"
