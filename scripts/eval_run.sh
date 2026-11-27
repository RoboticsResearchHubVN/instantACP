#!/bin/bash
# Evaluate every checkpoint of a Stage 1 run (reference targets, protocol of instantacp.evaluate) that has no result yet,
# then collect them into <run>/eval.csv. Usage: bash scripts/eval_run.sh logs/<run>
set -euo pipefail
cd "$(dirname "$0")/.."
R=$1
for c in "$R"/ckpt_*.pt; do
  [ -f "${c%.pt}_eval_reference.json" ] || uv run python -m instantacp.evaluate --ckpt "$c" > /dev/null 2>> "$R/eval_stderr.log"
done
uv run python tools/collect_eval.py "$R"
