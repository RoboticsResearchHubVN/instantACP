#!/bin/bash
# Stage 1 (contact tracker) of instantACP, from scratch, as reported in the README.
#   phase 1: 30,000 iterations on data/php_parkour
#   fine-tune: 8,000 iterations on data/php_parkour_refined from phase 1's last.pt, checkpoint every 500 iterations,
#              with --first_frame_share 0.25 (fine-tune only)
#   evaluation: every fine-tune checkpoint, once per clip from its first frame (scripts/eval_run.sh)
# Needs the data of scripts/prepare_data.sh. Usage: bash scripts/reproduce_stage1.sh <seed>   -> logs/stage1_s<seed>_{p1,ft}
set -uo pipefail
cd "$(dirname "$0")/.."
S=${1:?seed}
N=stage1_s$S
F="--pi_ema 0.995 --fused_adam --fused_rot --clip_focus 0.9 --start_jitter 0.05"
mkdir -p "logs/${N}_p1" "logs/${N}_ft"
uv run python -m instantacp.train_stage1 --log_dir "logs/${N}_p1" --seed "$S" --motion_dir data/php_parkour \
  --iterations 30000 $F > "logs/${N}_p1/stdout.log" 2>&1 || exit 1
uv run python -m instantacp.train_stage1 --log_dir "logs/${N}_ft" --seed "$S" --motion_dir data/php_parkour_refined \
  --target_min_steps 4 --init "logs/${N}_p1/last.pt" --iterations 8000 --ckpt_every 500 $F --first_frame_share 0.25 \
  > "logs/${N}_ft/stdout.log" 2>&1 || exit 1
bash scripts/eval_run.sh "logs/${N}_ft"
