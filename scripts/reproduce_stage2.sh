#!/bin/bash
# Stage 2 (contact planner + tracker co-training) of instantACP, as reported in the README.
#   planner:  20,000 offline steps on rollouts of the Stage 1 tracker               -> logs/stage2_planner
#   phase 1:  24,000 co-training iterations (eta brings the planner's targets in)    -> logs/stage2_p1
#   phase 2:  continue to 40,000 iterations with --term_window 2 --eta_rew_max 0.58  -> logs/stage2
#   evaluation: planner targets and reference targets, 296 clips, +-2 s termination window
# Needs the Stage 1 tracker (scripts/reproduce_stage1.sh). About 11 h on one RTX 5090.
# Usage: bash scripts/reproduce_stage2.sh [stage1 checkpoint] [seed]
set -uo pipefail
cd "$(dirname "$0")/.."
T=${1:-logs/stage1_s0_ft/last.pt}
S=${2:-0}
F="--pi_chunks 4 --pi_ema 0.995 --fused_adam --fused_rot --full_ckpt --abort_nonfinite"
source scripts/train_retry.sh
mkdir -p logs/stage2_planner

[ -f logs/stage2_planner/planner_020000.pt ] ||
  uv run python -m instantacp.train_planner_offline --tracker "$T" --steps 20000 --seed "$S" --log_dir logs/stage2_planner \
    > logs/stage2_planner/stdout.log 2>&1 || exit 1
[ -f logs/stage2_p1/last.pt ] ||
  train_retry train_stage2 logs/stage2_p1 24000 "$S" "--init $T --planner_init logs/stage2_planner/planner_020000.pt" "$F" || exit 1
[ -f logs/stage2/last.pt ] ||
  train_retry train_stage2 logs/stage2 40000 "$S" "--resume logs/stage2_p1/last.pt" "--term_window 2 --eta_rew_max 0.58 $F" || exit 1

C=logs/stage2/last.pt
uv run python -m instantacp.evaluate --ckpt $C --planner $C --term_window 2 --out logs/stage2/eval_planner_tw2.json > logs/stage2/eval_planner.log 2>&1
uv run python -m instantacp.evaluate --ckpt $C --term_window 2 --out logs/stage2/eval_reference_tw2.json > logs/stage2/eval_reference.log 2>&1
echo "results: logs/stage2/eval_planner_tw2.json, logs/stage2/eval_reference_tw2.json"
