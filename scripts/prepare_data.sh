#!/bin/bash
# Contact labels, refined clips and their labels (the data pipeline of the upstream ACP implementation):
#   data/php_parkour -> data/php_parkour_contacts -> data/php_parkour_refined -> data/php_parkour_refined_contacts
set -euo pipefail
cd "$(dirname "$0")/.."
W=${WORKERS:-24}
[ -s data/g1_description/g1_29dof.xml ] || uv run python tools/urdf_to_mjcf.py
uv run python -m instantacp.make_labels --workers "$W"
uv run python -m instantacp.refine_motion --out data/php_parkour_refined
uv run python -m instantacp.make_labels --motion_dir data/php_parkour_refined --workers "$W"
echo "refined clips: $(ls data/php_parkour_refined/*/*_motion.npz | wc -l)"
