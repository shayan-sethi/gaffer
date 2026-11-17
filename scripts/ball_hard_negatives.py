#!/usr/bin/env python3
"""
Hard negatives for the ball detector: a leg/boot alone, with NO ball anywhere nearby - so the model learns
"a leg is not the ball" instead of over-generalizing from the occlusion examples ("dark shape near a leg = maybe ball").
Same auto-labelling trick as ball_verifier_data.py's boot negatives, but sized for the detector (full frame windows,
not tiny 48x48 verifier crops), and written as plain images with no label (ball_train_scale.py treats a missing/empty
.txt as background).

For each run_dir: find a player's foot/leg box where the known ball track (if any) is far away (>= 3 body-heights),
cut a window around that foot large enough to look like a real detector input crop, and save it.
  python ball_hard_negatives.py <out_dir> <run_dir> [<run_dir> ...] [n_per_run=30]
"""
import sys, json, csv, random
from pathlib import Path
import numpy as np, cv2

OUT = Path(sys.argv[1])
run_dirs = [Path(a) for a in sys.argv[2:] if not a.isdigit()]
N_PER = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 30
rng = np.random.default_rng(1)
OUT.mkdir(parents=True, exist_ok=True)
n = 0
for D in run_dirs:
    meta = json.load(open(D / "meta.json")); ids = json.load(open(D / "identities.json"))
    fps = meta["fps"]; stride = meta["stride"]; first = meta["start_frame"]
    ball = {}
    for r in csv.DictReader(open(D / "ball_track.csv")):
        if r["x"] != "" and r["source"] in ("det", "interp"):
            ball[round(float(r["t"]), 2)] = (float(r["x"]), float(r["y"]))
    cap = cv2.VideoCapture(meta["video"]); made = 0; tries = 0
    entries = [(k, row, b) for k, I in ids.items() for row, b in I["rows"].items()]
    rng.shuffle(entries) if hasattr(rng, "shuffle") else random.shuffle(entries)
    for key, row, b in entries:
        if made >= N_PER or tries > N_PER * 6:
            break
        tries += 1
        h = b[3] - b[1]
        if h < 50:
            continue
        t = round(int(row) * stride / fps, 2)
        near_ball = any(abs(tt - t) < 0.3 and np.hypot(bx - (b[0] + b[2]) / 2, by - (b[3] - 0.1 * h)) < 3.0 * h for tt, (bx, by) in ball.items())
        if near_ball:
            continue                                    # skip: the real ball actually IS near this player right now
        fx, fy = (b[0] + b[2]) / 2, b[3] - 0.15 * h       # centre on the foot, not the whole body
        frame = first + int(row) * stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame); ok, im = cap.read()
        if not ok:
            continue
        side = rng.uniform(5.5, 9.0) * h
        x0, y0 = int(np.clip(fx - side / 2, 0, im.shape[1] - 1)), int(np.clip(fy - side / 2, 0, im.shape[0] - 1))
        x1, y1 = int(min(im.shape[1], x0 + side)), int(min(im.shape[0], y0 + side))
        crop = im[y0:y1, x0:x1]
        if crop.size and min(crop.shape[:2]) >= 200:
            cv2.imwrite(str(OUT / f"{D.name}_{frame}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 93]); made += 1; n += 1
    cap.release()
    print(D.name, "hard negatives:", made, flush=True)
print(f"{n} hard-negative images written to {OUT}", flush=True)
