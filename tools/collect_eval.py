"""Collect the evaluation jsons of a run's checkpoints into <run>/eval.csv (iteration, training hours, return, failures,
foot touch precision / recall and median placement error)."""

import glob
import json
import os
import sys

import torch

run = sys.argv[1]
rows = []
for j in sorted(glob.glob(os.path.join(run, "ckpt_*_eval_reference.json"))):
    r = json.load(open(j))
    ck = torch.load(j.replace("_eval_reference.json", ".pt"), map_location="cpu", weights_only=False)
    c = r["contacts"]
    feet = [b for b in c if "foot" in b or "ankle" in b][:2]
    f = lambda k: ";".join("" if c[b][k] is None else f"{c[b][k]:.3f}" for b in feet)  # noqa: E731
    rows.append((ck["iteration"], ck["wall_time"] / 3600, r["norm_return"], r["n_failed"], f("precision"), f("recall"), f("placement_median"), "|".join(r["failed"])))
rows.sort()
with open(os.path.join(run, "eval.csv"), "w") as fh:
    fh.write("iteration,train_wall_h,norm_return,n_failed,feet_precision,feet_recall,feet_placement_median,failed\n")
    for x in rows:
        fh.write(f"{x[0]},{x[1]:.4f},{x[2]:.4f},{x[3]},{x[4]},{x[5]},{x[6]},{x[7]}\n")
print(f"{len(rows)} checkpoints -> {run}/eval.csv")
