#!/usr/bin/env python3
"""
Players who were not on the tracker's starting frame (out of the picture, hidden) are never followed by SAM 2.  This adds them from the person detections:
a bib-wearer that no existing identity explains is followed as a detection track; tracks that do not overlap in time are chained into ONE new identity per missing player.
  python add_late_players.py <run_dir> <expected_players> [min_rows=10]      reads identities.json + dets.jsonl + sam2_frames/ ; adds N<k> identities (backup identities_before_late.json)
Run it before sam2_teams.py (the team then comes from the bib colour like for everybody else).
"""
import sys, json, shutil
from pathlib import Path
import numpy as np, cv2

D = Path(sys.argv[1]); EXPECT = int(sys.argv[2]); MINR = int(sys.argv[3]) if len(sys.argv) > 3 else 10
meta = json.load(open(D / "meta.json")); Y0 = int(meta["band_y0"]); Y1 = int(meta.get("band_y1", meta["height"])); W = meta["width"]
src = D / "identities_before_late.json"
if not src.exists():
    shutil.copy(D / "identities.json", src)
ids = json.load(open(src)); n0 = len(ids)
need = EXPECT - n0
if need <= 0:
    print(f"{n0} identities already; nothing to add"); sys.exit(0)
rows = sorted((json.loads(l) for l in open(D / "dets.jsonl")), key=lambda r: r["frame"])
mask = None
try:
    import os
    mp = os.environ.get("PITCH_MASK")
    mask = np.load(mp) if mp else None
except Exception:
    mask = None


def inter_min(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / (min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9)


def bib_ok(r, x):
    im = cv2.imread(str(D / "sam2_frames" / f"{r:05d}.jpg"))
    if im is None:
        return False
    x1, y1, x2, y2 = [int(v) for v in x[:4]]; h, w = y2 - y1, x2 - x1
    c = im[max(0, y1 - Y0 + int(.2 * h)):max(1, y1 - Y0 + int(.55 * h)), max(0, x1 + int(.2 * w)):max(1, x2 - int(.2 * w))]
    if c.size == 0:
        return False
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return float(np.mean((hsv[:, 1] >= 110) & (hsv[:, 2] >= 110))) >= 0.30


tracks = []                                              # each: list of (row, box)
for r, row in enumerate(rows):
    taken = [I["rows"][str(r)] for I in ids.values() if str(r) in I["rows"]]
    cand = []
    for x in row["dets"]:
        if not (x[4] >= 0.5 and x[3] - x[1] >= 70 and Y0 + 5 < x[3] <= Y1 and 0.12 <= (x[2] - x[0]) / (x[3] - x[1]) <= 0.8):
            continue
        if mask is not None and not mask[min(mask.shape[0] - 1, int(x[3])), min(mask.shape[1] - 1, int((x[0] + x[2]) / 2))]:
            continue
        if any(inter_min(x[:4], t[:4]) > 0.35 for t in taken):
            continue                                     # an existing identity already explains this person
        if not bib_ok(r, x):
            continue
        cand.append(x[:4])
    for b in cand:
        h = max(b[3] - b[1], 40.0); best = None
        for t in tracks:
            lr, lb = t[-1]
            if 0 < r - lr <= 3 and np.hypot((b[0] + b[2]) / 2 - (lb[0] + lb[2]) / 2, b[3] - lb[3]) < 0.8 * h and (best is None or r - lr < r - best[-1][0]):
                best = t
        if best is not None and best[-1][0] != r:
            best.append((r, b))
        elif best is None:
            tracks.append([(r, b)])
tracks = [t for t in tracks if len(t) >= MINR]
tracks.sort(key=lambda t: -len(t))
chains = []                                              # chain tracks that do not overlap in time into one identity (greedy, longest first, at most `need` identities)
for t in tracks:
    a, b = t[0][0], t[-1][0]
    for ch in chains:
        if all(b < c[0][0] or a > c[-1][0] for c in ch):
            ch.append(t); break
    else:
        if len(chains) < need:
            chains.append([t])
chains.sort(key=lambda ch: -sum(len(t) for t in ch))
out = dict(ids)
for k, ch in enumerate(chains[:need]):
    rr = {}
    for t in ch:
        for r, b in t:
            rr[str(r)] = [float(v) for v in b] + [0]
    out[str(n0 + k)] = dict(label=f"N{n0 + k + 1}", team="X", role="P", rows=rr)
    print(f"added N{n0 + k + 1}: {len(rr)} rows from {len(ch)} detection track(s), rows {min(map(int, rr))}-{max(map(int, rr))}")
if not chains:
    print("no unexplained bib-wearer found (so the missing player never showed up, or was hidden)")
json.dump(out, open(D / "identities.json", "w"))
