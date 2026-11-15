#!/usr/bin/env python3
"""
One body, one identity. SAM 2 sometimes puts two identities on the same person (the box of one lands on the other's body and both follow him).
On every row where two identities overlap (IoU > 0.6) the one that is FARTHER from where he was last seen on his own is the intruder: his box is removed
for that row (he is shown as hidden, which is honest) and the identity that belongs there keeps the body.
  python dedup_identities.py <run_dir>     reads identities.json (backup identities_before_dedup.json), writes identities.json and dedup_report.txt
"""
import sys, json, shutil
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]); src = D / "identities_before_dedup.json"
if not src.exists():
    shutil.copy(D / "identities.json", src)
ids = json.load(open(src)); IOU = 0.6


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


rows_of = {k: {int(r): b for r, b in I["rows"].items()} for k, I in ids.items()}
allrows = sorted({r for d in rows_of.values() for r in d})
last_good = {}                                             # centre (x, foot y) and height of each identity the last time he was alone on his body
removed = {k: 0 for k in ids}
ctr = lambda b: np.array([(b[0] + b[2]) / 2, b[3]])
for r in allrows:
    here = {k: d[r] for k, d in rows_of.items() if r in d}
    keys = list(here); bad = set()
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a in bad or b in bad or iou(here[a], here[b]) <= IOU:
                continue
            def away(k):                                   # distance from his last good position, in his own body heights (a never-seen-alone identity is "far")
                if k not in last_good:
                    return 9.0
                p, h = last_good[k]; return float(np.linalg.norm(ctr(here[k]) - p) / max(h, 40.0))
            bad.add(a if away(a) > away(b) else b)
    for k in keys:
        if k in bad:
            del rows_of[k][r]; removed[k] += 1
        elif not any(iou(here[k], here[q]) > IOU for q in keys if q != k):
            last_good[k] = (ctr(here[k]), here[k][3] - here[k][1])
rep = ["rows removed because two identities sat on one body:"]
for k, I in ids.items():
    I["rows"] = {str(r): b for r, b in sorted(rows_of[k].items())}
    rep.append(f"  {I['label']}: {removed[k]} rows removed, {len(I['rows'])} left")
json.dump(ids, open(D / "identities.json", "w")); open(D / "dedup_report.txt", "w").write("\n".join(rep)); print("\n".join(rep))
