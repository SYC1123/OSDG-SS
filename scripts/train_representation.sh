#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SOURCE="${1:?Usage: train_representation.sh gtav|synthia [extra arguments]}"
shift
PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-configs/${SOURCE}_r50_matched.json}"
[ -f "$CONFIG" ] || CONFIG="configs/${SOURCE}_r50.json"
exec "$PYTHON" tools/train.py --config "$CONFIG" \
  --stage representation --train-manifest "data/${SOURCE}_train.json" \
  --calibration-manifest "data/${SOURCE}_calibration.json" \
  --output "runs/${SOURCE}/representation" "$@"
