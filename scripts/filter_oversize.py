#!/usr/bin/env python3
"""Drops person detections that are far too big to be a player on the pitch (the camera operator / a bystander standing beside the camera).
Scale-free and automatic: the median height of the confident detections in the clip is the typical player height; any box taller than FACTOR times that is removed.
  python filter_oversize.py <run_dir> [factor=3.0]      rewrites <run_dir>/dets.jsonl (original kept as dets_unfiltered.jsonl)"""
import sys, json, shutil
import numpy as np
from pathlib import Path
D = Path(sys.argv[1]); FACTOR = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
rows = [json.loads(l) for l in open(D / "dets.jsonl")]
hs = [d[3] - d[1] for r in rows for d in r["dets"] if d[4] >= 0.5]
if not hs:
    sys.exit("no confident detections to size against")
med = float(np.median(hs)); lim = FACTOR * med
shutil.copy(D / "dets.jsonl", D / "dets_unfiltered.jsonl")
kept = dropped = 0
with open(D / "dets.jsonl", "w") as f:
    for r in rows:
        keep = [d for d in r["dets"] if (d[3] - d[1]) <= lim]
        dropped += len(r["dets"]) - len(keep); kept += len(keep); r["dets"] = keep
        f.write(json.dumps(r) + "\n")
print(f"median player height {med:.0f} px; removed boxes taller than {lim:.0f} px: {dropped} of {kept + dropped}")
