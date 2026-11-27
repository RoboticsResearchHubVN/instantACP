#!/bin/bash
# Sourced by the reproduce scripts. With --abort_nonfinite a Stage 2 / 3 run exits with code 3 when a loss turns non-finite
# or the critic diverges; train_retry resumes it from its last full checkpoint at least 500 iterations before the abort,
# with a new seed, up to 3 times.
#   train_retry <module> <log_dir> <iterations> <seed> "<start flags>" "<flags kept on resume>"
train_retry() {
  local M=$1 D=$2 I=$3 S=$4 START=$5 KEEP=$6 rc A R try
  mkdir -p "$D"
  # shellcheck disable=SC2086
  uv run python -m "instantacp.$M" $START --seed "$S" --iterations "$I" --log_dir "$D" $KEEP > "$D/stdout.log" 2>&1; rc=$?
  for try in 1 2 3; do
    [ $rc -eq 0 ] && return 0
    A=$(grep -oE "^it [0-9]+" "$D/stdout.log" | tail -1 | grep -oE "[0-9]+")
    R=$(ls "$D"/full_*.pt 2>/dev/null | awk -v a="${A:-0}" '{n=$0; sub(/.*full_/,"",n); sub(/\.pt/,"",n); if (n+0 <= a-500) f=$0} END{print f}')
    [ -n "$R" ] || { echo "$D: rc=$rc and no full checkpoint before iteration ${A:-?}"; return $rc; }
    mv "$D/stdout.log" "$D/stdout.abort$try.log"
    echo "$(date "+%F %T") $D: rc=$rc at iteration $A, resuming from $R with seed $S$try"
    # shellcheck disable=SC2086
    uv run python -m "instantacp.$M" --resume "$R" --seed "$S$try" --iterations "$I" --log_dir "$D" $KEEP > "$D/stdout.log" 2>&1; rc=$?
  done
  return $rc
}
