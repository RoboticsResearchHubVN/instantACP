#!/bin/bash
# Stage 3 (reference following + goal reaching on procedural terrain) of instantACP, as reported in the README.
#   30,000 iterations from the Stage 2 checkpoint                                   -> logs/stage3_s<seed>
#   evaluation: goal reaching (16 episodes per terrain type and level, on the training terrains and on held-out
#   terrain seed 1), and reference following through the planner / with reference contacts (296 clips)
# Needs the Stage 2 checkpoint (scripts/reproduce_stage2.sh). About 8 h on one RTX 5090.
# Usage: bash scripts/reproduce_stage3.sh [seed] [stage2 checkpoint]
set -uo pipefail
cd "$(dirname "$0")/.."
S=${1:-0}
INIT=${2:-logs/stage2/last.pt}
D=logs/stage3_s$S
F="--term_window 2 --pi_chunks 4 --pi_ema 0.995 --label_chunk 100000 --full_ckpt --abort_nonfinite \
   --twin_vfs --ref_contact_frac 0.25 --pit_depth 1.0 --goal_evict quality \
   --w_style 20 --style_feat fd --w_face 10 --level_mix 0.2 --type_alloc adaptive"
source scripts/train_retry.sh

[ -f $D/last.pt ] || train_retry train_stage3 $D 30000 "$S" "--init $INIT" "$F" || exit 1

C=$D/last.pt
uv run python -m instantacp.evaluate_goal --ckpt $C --episodes 16 --out $D/eval_goal16.json > $D/eval_goal16.log 2>&1
uv run python -m instantacp.evaluate_goal --ckpt $C --episodes 16 --terrain_seed 1 --out $D/eval_goal_heldout.json > $D/eval_goal_heldout.log 2>&1
uv run python -m instantacp.evaluate --ckpt $C --planner $C --term_window 2 --out $D/eval_planner_tw2.json > $D/eval_planner.log 2>&1
uv run python -m instantacp.evaluate --ckpt $C --term_window 2 --out $D/eval_reference_tw2.json > $D/eval_reference.log 2>&1
grep -h "^success" $D/eval_goal16.log $D/eval_goal_heldout.log
