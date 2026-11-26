#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SOURCE="${1:?Usage: evaluate_targets.sh gtav|synthia [extra arguments]}"
shift
PYTHON="${PYTHON:-python}"
for TARGET in cityscapes bdd100k mapillary; do
  "$PYTHON" tools/evaluate.py --checkpoint "runs/${SOURCE}/regularization/last.pth" \
    --manifest "data/${TARGET}_val.json" --calibration "runs/${SOURCE}/calibration_pcrs.json" \
    --output "runs/${SOURCE}/evaluation/${TARGET}" "$@"
done
