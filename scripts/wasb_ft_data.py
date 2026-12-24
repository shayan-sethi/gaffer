#!/usr/bin/env python3
"""Build a fine-tuning set for WASB from our own ball tracks (no manual labels).
Positives: 1024x576 tiles with the confirmed ball in 3 consecutive frames; negatives: tiles that do not contain it
(incl. goal-area tiles, where a spare ball rests). Held out: video frames 63200-65550 (43:14 window + test clip).
  python wasb_ft_data.py <out_dir> [n_train_pos=3000] [n_val_pos=400]"""
import sys, json, csv, random, glob, os
import numpy as np, cv2
from pathlib import Path
OUT = Path(sys.argv[1]); NTP = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; NVP = int(sys.argv[3]) if len(sys.argv) > 3 else 400
RUNS = Path(__file__).resolve().parents[1] / ".local_data" / "runs"; VIDEO = None
HOLD = (63200, 65550); VAL_RUN = "fresh_3100"; SKIP = {"norm_2478"}
TW, TH, Y0 = 1024, 576, 560
random.seed(7)
det = {}; split = {}
for d in sorted(RUNS.glob("*/ball_track.csv")):
    run = d.parent.name
    if run in SKIP: continue
    m = json.load(open(d.parent / "meta.json")); st = int(m["start_frame"]); VIDEO = VIDEO or m["video"]
    if "Eltham Goals" not in m["video"] or "2024" not in m["video"]: continue
    for r in csv.DictReader(open(d)):
        if r["source"] != "det" or r["x"] == "" or float(r["conf"]) < 0.6: continue
        f = st + int(round(float(r["t"]) * 25))
        if HOLD[0] <= f <= HOLD[1]: continue
        if f not in det or float(r["conf"]) > det[f][2]:
            det[f] = (float(r["x"]), float(r["y"]), float(r["conf"])); split[f] = "val" if run == VAL_RUN else "train"
print("unique confident frames:", len(det), "train", sum(1 for s in split.values() if s == "train"), "val", sum(1 for s in split.values() if s == "val"))
def ok3(f):
    if not all(g in det for g in (f - 1, f, f + 1)): return False
    return all(np.hypot(det[g + 1][0] - det[g][0], det[g + 1][1] - det[g][1]) <= 90 for g in (f - 1, f)) and split[f] == split[f - 1] == split[f + 1]
cands = {"train": [f for f in det if ok3(f) and split[f] == "train"], "val": [f for f in det if ok3(f) and split[f] == "val"]}
print("valid triplets:", {k: len(v) for k, v in cands.items()})
samples = []
for sp, npos in (("train", NTP), ("val", NVP)):
    fs = random.sample(cands[sp], min(npos, len(cands[sp])))
    for f in fs:
        bx, by = det[f][0], det[f][1]
        x0 = int(np.clip(bx - random.uniform(60, TW - 60), 0, 2560 - TW)); y0 = int(np.clip(by - random.uniform(60, TH - 60), Y0, 1440 - TH))
        samples.append(dict(split=sp, f=f, x0=x0, y0=y0, kind="pos"))
    nneg = int(len(fs) * 0.4)
    for f in random.sample(cands[sp], min(nneg, len(cands[sp]))):
        pts = [(det[g][0], det[g][1]) for g in (f - 1, f, f + 1)]
        for _ in range(20):
            goal = random.random() < 0.5
            x0 = random.choice([0, 1536]) if goal else random.randrange(0, 2560 - TW + 1, 8)
            y0 = random.randrange(Y0, 1440 - TH + 1, 8)
            if goal and random.random() < 0.7: y0 = Y0 + random.choice([0, 64, 128])
            if not any(x0 - 40 <= px <= x0 + TW + 40 and y0 - 40 <= py <= y0 + TH + 40 for px, py in pts):
                samples.append(dict(split=sp, f=f, x0=x0, y0=y0, kind="neg_goal" if goal else "neg")); break
print("samples:", {sp: sum(1 for s in samples if s["split"] == sp) for sp in ("train", "val")})
need = {}
for i, s in enumerate(samples):
    s["id"] = i
    for slot, g in enumerate((s["f"] - 1, s["f"], s["f"] + 1)): need.setdefault(g, []).append((i, slot))
for sp in ("train", "val"): (OUT / sp).mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(VIDEO); last = -10; n = 0
for g in sorted(need):
    if g != last + 1: cap.set(1, g)
    ok, fr = cap.read(); last = g
    if not ok: continue
    for i, slot in need[g]:
        s = samples[i]; c = fr[s["y0"]:s["y0"] + TH, s["x0"]:s["x0"] + TW]
        cv2.imwrite(str(OUT / s["split"] / f"{i}_{slot}.jpg"), cv2.resize(c, (512, 288), interpolation=cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    n += 1
    if n % 500 == 0: print("frames", n, "of", len(need), flush=True)
for s in samples:
    s["ball"] = [] if s["kind"] != "pos" else [[round((det[g][0] - s["x0"]) * 512 / TW, 1), round((det[g][1] - s["y0"]) * 288 / TH, 1)] for g in (s["f"] - 1, s["f"], s["f"] + 1)]
json.dump(samples, open(OUT / "manifest.json", "w")); print("done", len(samples))
