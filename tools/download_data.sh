#!/bin/bash
# Download the Unitree G1 description (BSD-3-Clause) and the five PHP parkour G1 training bundles
# (amazon-far/php_parkour, release training-motion-examples-v1; 296 clips), then build the G1 MJCF.
# Each bundle is checked against the sha256 of the upstream release-assets.json and extracted to
# data/php_parkour/motions-<name>/. Re-running skips what is already there. The data is not
# redistributed in this repository.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
API=https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main
mkdir -p data/g1_description/meshes data/php_parkour data/_dl
[ -s data/g1_description/g1_29dof_rev_1_0.urdf ] ||
  curl -sfL -o data/g1_description/g1_29dof_rev_1_0.urdf "$HF/resolve/main/robot_description/g1/g1_29dof_rev_1_0.urdf"
for f in $(curl -s "$API/robot_description/g1/meshes" | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]"); do
  [ -s "data/g1_description/meshes/$(basename "$f")" ] || curl -sfL -o "data/g1_description/meshes/$(basename "$f")" "$HF/resolve/main/$f"
done
PHP=https://github.com/amazon-far/php_parkour/releases/download/training-motion-examples-v1
while read -r name sha; do
  out=data/php_parkour/motions-$name; tgz=data/_dl/php-motions-$name-v1.tar.gz
  [ -d "$out" ] && [ -n "$(ls "$out"/*_motion.npz 2>/dev/null)" ] && continue
  if ! echo "$sha  $tgz" | sha256sum -c --status 2>/dev/null; then curl -sfL -o "$tgz" "$PHP/php-motions-$name-v1.tar.gz"; fi
  echo "$sha  $tgz" | sha256sum -c --quiet
  mkdir -p "$out.tmp" && tar -xzf "$tgz" -C "$out.tmp"
  # the archives hold the clip files at their top level or under one folder
  src="$out.tmp"; [ -z "$(ls "$src"/*_motion.npz 2>/dev/null)" ] && src=$(dirname "$(ls "$out.tmp"/*/*_motion.npz | head -1)")
  mkdir -p "$out" && mv "$src"/* "$out"/ && rm -rf "$out.tmp"
done <<'LIST'
locomotion 2397220209b5ce32cd886340f5b12f62821f17e40bff0d2958b1a70295a08dcf
low-step 1f63ee82004d6e705d64b293a9ff6988304ea757394d309209eeabb1b5ee8809
high-step c4cf035cf2a81336a42277584ef65ee16044f9c5f9d921b08e84c1adaab7381d
low-climb-76 1d94450645e5f6ae457c65425bd06b56851ca3793b1e2d9fdd80bba4821e533a
high-climb-76 045b7ef2ce2231fc8a27aaba16e86d67bb43435d40754df4e0f1ad02ad6e6e05
LIST
rm -rf data/_dl
for d in data/php_parkour/motions-*; do echo "$d: $(ls "$d"/*_motion.npz | wc -l) clips"; done
echo "total: $(ls data/php_parkour/*/*_motion.npz | wc -l) clips (expected 296)"
[ -s data/g1_description/g1_29dof.xml ] || uv run python tools/urdf_to_mjcf.py
