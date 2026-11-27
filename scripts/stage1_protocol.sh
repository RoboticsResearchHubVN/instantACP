#!/bin/bash
# Original Stage 1 recipe and protocol of the upstream ACP implementation's best run (acp_stage1_ft, ckpt 4000: 0.835 / 4 failed): 30,000 iterations on the
# published clips (default --target_min_steps 10), then a fine-tune on the refined clips with --target_min_steps 4 from that
# run's last.pt, with a checkpoint every 500 iterations (later checkpoints get worse, so the fine-tune is evaluated finely).
# Usage: bash scripts/stage1_protocol.sh <name> <seed> [training flags...]   -> logs/<name>_p1, logs/<name>_ft
set -uo pipefail
cd "$(dirname "$0")/.."
N=$1; SEED=$2; shift 2
mkdir -p "logs/${N}_p1" "logs/${N}_ft"
uv run python -m instantacp.train_stage1 --log_dir "logs/${N}_p1" --seed "$SEED" --motion_dir "${DATA_P1:-data/php_parkour}" \
  --iterations 30000 "$@" > "logs/${N}_p1/stdout.log" 2>&1 || exit 1
uv run python -m instantacp.train_stage1 --log_dir "logs/${N}_ft" --seed "$SEED" --motion_dir "${DATA_FT:-data/php_parkour_refined}" \
  --target_min_steps 4 --init "logs/${N}_p1/last.pt" --iterations 8000 --ckpt_every 500 "$@" > "logs/${N}_ft/stdout.log" 2>&1 || exit 1
bash scripts/eval_run.sh "logs/${N}_ft"
