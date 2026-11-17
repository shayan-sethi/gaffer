#!/usr/bin/env python3
"""
EXPERIMENT: track the ball with SAM 2 mask propagation alone, the same way sam2_track2.py tracks players - seed one box
on a confident ball position, then propagate forward with no re-detection at all, and see how far it gets before it drifts.
Reuses the run's already-extracted sam2_frames/ (no re-extraction needed). Writes <out>/sam2_ball.csv (frame, x1,y1,x2,y2 or
empty if the mask vanished) and compares against the trusted ball_track.csv wherever both exist, printing the drift over time.

  python sam2_ball_track.py <run_dir> <seed_row> [n_frames=all]
"""
import sys, csv, json, math
from pathlib import Path
import numpy as np, cv2, torch

D = Path(sys.argv[1]); SEED = int(sys.argv[2]); N_LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
sys.path.insert(0, str(Path(__file__).resolve().parent)); import device
device.add_sam2_to_path()
from sam2.build_sam import build_sam2_video_predictor

meta = json.load(open(D / "meta.json")); Y0 = int(meta.get("band_y0", 0))
FR = D / "sam2_frames"; N = len(list(FR.glob("*.jpg")))
if N_LIMIT:
    N = min(N, SEED + N_LIMIT)

trusted = {}                                            # row -> (x, y) from the already-validated ball tracker, for comparison only
for r in csv.DictReader(open(D / "ball_track.csv")):
    if r["x"] != "" and r["source"] in ("det", "interp"):
        trusted[round(float(r["t"]) * 12.5)] = (float(r["x"]), float(r["y"]))

seed_box = None
for dr in range(0, 6):
    if SEED + dr in trusted:
        x, y = trusted[SEED + dr]; seed_box = (x - 10, y - 10, x + 10, y + 10); SEED = SEED + dr; break
if seed_box is None:
    sys.exit(f"no trusted ball position within 6 rows of {SEED} to seed from")
print(f"seeding SAM 2 on the ball at row {SEED}: box {[round(v) for v in seed_box]}", flush=True)

dev = device.pick_device(); print("device:", dev, flush=True)
pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml", device.sam2_checkpoint(), device=dev)
out = {}
with torch.inference_mode(), device.autocast(dev):
    st = pred.init_state(video_path=str(FR), offload_video_to_cpu=True, offload_state_to_cpu="1")
    pred.add_new_points_or_box(st, frame_idx=SEED, obj_id=0, box=np.array([seed_box[0], seed_box[1] - Y0, seed_box[2], seed_box[3] - Y0], np.float32))
    for fi, oids, logits in pred.propagate_in_video(st, start_frame_idx=SEED, max_frame_num_to_track=N - 1 - SEED):
        m = (logits > 0).cpu().numpy()[:, 0][0]
        ys, xs = np.where(m)
        if len(xs) > 0:
            out[fi] = [float(xs.min()), float(ys.min() + Y0), float(xs.max()), float(ys.max() + Y0), int(len(xs))]

path = D / "sam2_ball.csv"
with open(path, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "x1", "y1", "x2", "y2", "mask_px"])
    for fi in sorted(out):
        w.writerow([fi] + out[fi])
print(f"wrote {path}, {len(out)}/{N - SEED} rows had a mask", flush=True)

# drift check: compare against the trusted ball position wherever both exist
rows = sorted(out)
print("\nrow  t(s)  SAM2 box (w x h, px)   vs trusted ball    drift(px)")
drifted_at = None
for fi in rows:
    b = out[fi]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; w_, h_ = b[2] - b[0], b[3] - b[1]
    if fi in trusted:
        tx, ty = trusted[fi]; d = math.hypot(cx - tx, cy - ty)
        flag = "  <-- DRIFTED" if d > 40 and drifted_at is None else ("" if d <= 40 else "")
        if d > 40 and drifted_at is None:
            drifted_at = fi
        if fi % 5 == 0 or flag:
            print(f"{fi:4d} {fi/12.5:5.1f}  {w_:4.0f}x{h_:<4.0f} px={b[4]:<5d}  trusted=({tx:.0f},{ty:.0f})  drift={d:5.0f}{flag}")
if drifted_at is not None:
    print(f"\nFirst clear drift (>40px from the trusted ball track) at row {drifted_at}, t={drifted_at/12.5:.1f}s"
          f" ({(drifted_at - SEED)/12.5:.1f}s after the seed)")
else:
    print("\nNo clear drift >40px found against the trusted track in the overlap we have.")
