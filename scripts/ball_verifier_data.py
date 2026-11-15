#!/usr/bin/env python3
"""
Auto-labelled crops for a BALL vs NOT-BALL verifier (no hand labelling).
  positives : detections of the ball model with confidence >= 0.85 that the tracker kept (a confident, consistent ball)
  negatives : OTHER candidates of the same frame (confidence 0.25 .. 0.9) that are far from that ball (>= 2.5 body heights): there is only one match ball,
              so these are boots / socks / white spots - exactly what the tracker keeps picking up.
  python ball_verifier_data.py <out_dir> <run_dir> [<run_dir> ...]
Each run_dir needs meta.json, ball_hi.jsonl, ball_track.csv, identities.json. Writes <out_dir>/pos/*.png, neg/*.png and index.json.
"""
import sys, json, csv
from pathlib import Path
import numpy as np, cv2

OUT = Path(sys.argv[1]); runs = [Path(r) for r in sys.argv[2:]]
(OUT / "pos").mkdir(parents=True, exist_ok=True); (OUT / "neg").mkdir(parents=True, exist_ok=True)
S = 48; counts = {"pos": 0, "neg": 0}; rng = np.random.default_rng(0)


def crop(im, b):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; side = max(b[2] - b[0], b[3] - b[1]) * 2.4 + 16
    x0, y0 = int(cx - side / 2), int(cy - side / 2); x1, y1 = int(cx + side / 2), int(cy + side / 2)
    pad = max(0, -x0, -y0, x1 - im.shape[1], y1 - im.shape[0])
    if pad:
        im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REFLECT); x0 += pad; x1 += pad; y0 += pad; y1 += pad
    c = im[y0:y1, x0:x1]
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA) if c.size else None


for D in runs:
    meta = json.load(open(D / "meta.json")); B = [json.loads(l) for l in open(D / "ball_hi.jsonl")]
    ids = json.load(open(D / "identities.json")); hs = [b[3] - b[1] for I in ids.values() for b in I["rows"].values()]; BH = float(np.median(hs))
    first = B[0]["frame"]; rowfr = {int(meta["start_frame"]) + r * int(meta["stride"]): r for r in range(2000)}
    allb = {}
    for r_ in csv.DictReader(open(D / "ball_track.csv")):
        if r_["x"] != "" and r_["source"] in ("det", "interp"):
            allb[int(round(float(r_["t"]) * 25)) + first] = (float(r_["x"]), float(r_["y"]))
    tr_near = lambda f_: [allb[q] for q in range(f_ - 2, f_ + 3) if q in allb]
    tr = {}
    for r in csv.DictReader(open(D / "ball_track.csv")):
        if r["x"] != "" and r["source"] == "det" and float(r["conf"]) >= 0.85:
            tr[int(round(float(r["t"]) * 25))] = (float(r["x"]), float(r["y"]))
    cap = cv2.VideoCapture(meta["video"]); cap.set(cv2.CAP_PROP_POS_FRAMES, first); f = first; want = {b["frame"]: b for b in B}; last = B[-1]["frame"]
    tag = D.name; n0 = dict(counts)
    while f <= last:
        ok, im = cap.read()
        if not ok:
            break
        b = want.get(f)
        if b is not None:
            ball = tr.get(f - first)
            if ball is not None:
                cands = b["cands"]
                for c in cands:
                    cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2; d = np.hypot(cx - ball[0], cy - ball[1])
                    if d <= 12 and c[4] >= 0.85 and rng.random() < 0.5:
                        k = crop(im, c)
                        if k is not None:
                            cv2.imwrite(str(OUT / "pos" / f"{tag}_{f}_{counts['pos']}.png"), k); counts["pos"] += 1
                    elif d >= 2.5 * BH and 0.25 <= c[4] < 0.9:
                        k = crop(im, c)
                        if k is not None:
                            cv2.imwrite(str(OUT / "neg" / f"{tag}_{f}_{counts['neg']}.png"), k); counts["neg"] += 1
        if f in rowfr:                                                  # BOOT negatives: the foot area of every tracked player where no confident ball is next to it
            r_ = rowfr[f]
            if r_ % 3 == 0:
                for I in ids.values():
                    bx = I["rows"].get(str(r_))
                    if not bx:
                        continue
                    h_ = bx[3] - bx[1]; fx_, fy_ = (bx[0] + bx[2]) / 2, bx[3] - 0.06 * h_
                    if any(np.hypot(fx_ - p_[0], fy_ - p_[1]) < 0.7 * h_ for p_ in tr_near(f)):
                        continue
                    k = crop(im, [fx_ - 0.1 * h_, fy_ - 0.1 * h_, fx_ + 0.1 * h_, fy_ + 0.1 * h_])
                    if k is not None and rng.random() < 0.6:
                        cv2.imwrite(str(OUT / "neg" / f"{tag}_foot_{f}_{counts['neg']}.png"), k); counts["neg"] += 1
        f += 1
    print(tag, "pos", counts["pos"] - n0["pos"], "neg", counts["neg"] - n0["neg"], flush=True)
json.dump(counts, open(OUT / "index.json", "w")); print(counts)
