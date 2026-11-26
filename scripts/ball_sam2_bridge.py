#!/usr/bin/env python3
"""
BOUNDED SAM 2 ball bridge: for each real hidden gap in ball_track.csv (source=='lost'), seed SAM 2 on the last confident
ball position before the gap, propagate forward ONLY through that gap's own length (never further, never unsupervised),
then check the result against the NEXT confident ball position after the gap - accept the SAM 2 path only if it lands
close to where the ball actually was next seen; otherwise discard it and leave the gap as 'lost'.

This is the bounded version of sam2_ball_track.py: that experiment showed SAM 2 can hold the ball for several seconds but
will eventually drift onto something else with full confidence and no warning sign - so every bridge here is re-checked
against ground truth at the far end before being trusted, and nothing propagates further than the single gap it is filling.

  python ball_sam2_bridge.py <run_dir> [min_gap_s=0.3] [max_gap_s=2.0] [accept_bh=1.0]
Writes <run_dir>/ball_track_bridged.csv (does not touch ball_track.csv) and prints which gaps were accepted/rejected.
"""
import sys, csv, json, math
from pathlib import Path
import numpy as np, cv2, torch

D = Path(sys.argv[1]); MIN_GAP_S = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
MAX_GAP_S = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
ACCEPT_BH = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
sys.path.insert(0, str(Path(__file__).resolve().parent)); import device
device.add_sam2_to_path()
from sam2.build_sam import build_sam2_video_predictor

meta = json.load(open(D / "meta.json")); Y0 = int(meta.get("band_y0", 0))
ids = json.load(open(D / "identities.json")); hs = [b[3] - b[1] for I in ids.values() for b in I["rows"].values()]
BH = float(np.median(hs))
rows = list(csv.DictReader(open(D / "ball_track.csv")))
FR = D / "sam2_frames"; NF = len(list(FR.glob("*.jpg")))
row_of_t = lambda t: round(t * 12.5)                      # sam2_frames / identities.json row index, matching ball_kalman's own convention

# find real hidden gaps and their anchors (last confident point before, first confident point after)
gaps = []; i = 0
while i < len(rows):
    if rows[i]["source"] == "lost":
        j = i
        while j < len(rows) and rows[j]["source"] == "lost":
            j += 1
        dur = float(rows[j - 1]["t"]) - float(rows[i]["t"]) + 0.04
        a = next((rows[k] for k in range(i - 1, -1, -1) if rows[k]["x"] != "" and rows[k]["source"] in ("det", "interp")), None)
        b = next((rows[k] for k in range(j, len(rows)) if rows[k]["x"] != "" and rows[k]["source"] in ("det", "interp")), None)
        if MIN_GAP_S <= dur <= MAX_GAP_S and a and b:
            gaps.append(dict(i=i, j=j, dur=dur, a=a, b=b))
        i = j
    else:
        i += 1
print(f"{len(gaps)} gap(s) between {MIN_GAP_S}s and {MAX_GAP_S}s to try bridging", flush=True)
if not gaps:
    sys.exit(0)

dev = device.pick_device()
import os
pred = build_sam2_video_predictor(os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_b+.yaml"), os.environ.get("SAM2_CKPT") or device.sam2_checkpoint(), device=dev)   # same config as sam2_track2.py: the default checkpoint is base_plus
results = {}
with torch.inference_mode(), device.autocast(dev):
    st = pred.init_state(video_path=str(FR), offload_video_to_cpu=True, offload_state_to_cpu="1")
    for g in gaps:
        fa, fb = row_of_t(float(g["a"]["t"])), row_of_t(float(g["b"]["t"]))
        if fb <= fa or fb >= NF:
            continue
        ax, ay = float(g["a"]["x"]), float(g["a"]["y"])
        oi = g["i"]                                                     # unique object id per gap
        pred.add_new_points_or_box(st, frame_idx=fa, obj_id=oi, box=np.array([ax - 10, ay - 10 - Y0, ax + 10, ay + 10 - Y0], np.float32))
        path = {}
        for fi, oids, logits in pred.propagate_in_video(st, start_frame_idx=fa, max_frame_num_to_track=fb - fa):
            k = list(oids).index(oi) if oi in oids else None
            if k is None:
                continue
            m = (logits > 0).cpu().numpy()[:, 0][k]; ys, xs = np.where(m)
            if len(xs) > 0:
                path[fi] = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2 + Y0)
        results[g["i"]] = (fa, fb, path)

out = [dict(r) for r in rows]
accepted = rejected = 0
for g in gaps:
    fa, fb, path = results.get(g["i"], (None, None, {}))
    if fb not in path:
        print(f"  t={g['a']['t']}-{g['b']['t']}  REJECTED (SAM 2 lost the mask before reaching the far end)"); rejected += 1; continue
    end_x, end_y = path[fb]; tx, ty = float(g["b"]["x"]), float(g["b"]["y"])
    end_err = math.hypot(end_x - tx, end_y - ty)
    if end_err > ACCEPT_BH * BH:
        print(f"  t={g['a']['t']}-{g['b']['t']}  REJECTED (SAM 2 landed {end_err:.0f}px from the real next position, > {ACCEPT_BH} body-heights)"); rejected += 1; continue
    print(f"  t={g['a']['t']}-{g['b']['t']}  ACCEPTED (SAM 2 landed {end_err:.0f}px from the real next position)"); accepted += 1
    for k in range(g["i"], g["j"]):
        fi = row_of_t(float(rows[k]["t"]))
        if fi in path:
            out[k]["x"], out[k]["y"] = round(path[fi][0], 1), round(path[fi][1], 1)
            out[k]["source"] = "sam2_bridge"; out[k]["conf"] = 0.3                 # modest, honest confidence - this is a bridged guess, not a detection
p = D / "ball_track_bridged.csv"
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["frame", "t", "x", "y", "conf", "source", "gap_len"]); w.writeheader()
    for r in out:
        w.writerow({k: r.get(k, "") for k in w.fieldnames})
print(f"\n{accepted} accepted, {rejected} rejected -> {p}", flush=True)
