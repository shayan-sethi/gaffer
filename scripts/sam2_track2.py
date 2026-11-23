#!/usr/bin/env python3
"""
SAM 2 per-player tracking WITH detection anchoring, for any fixed-camera clip (no teams, no locker).
 1. seeds = person detections on the frame closest to EXPECT players (env EXPECT) with the least overlap
 2. SAM 2 follows every seed; every CH rows the masks are compared with the person detections:
      - a mask that sits on no detection any more (drifted onto an occluder / background) is pulled back to the nearest unclaimed detection
      - a player whose mask vanished (left the frame, hidden behind someone) is re-attached to an unclaimed detection that looks like him
        (torso colour + size), as soon as one appears
 3. writes identities.json (label N1..Nk, team X = not decided yet), sam2_tracks.json, sam2_track_report.txt
  python sam2_track2.py <out_dir> <band_y1> [min_h=70]
"""
import sys, os, json, time
from pathlib import Path
import numpy as np, cv2, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent)); import device
device.add_sam2_to_path()
from sam2.build_sam import build_sam2_video_predictor

D = Path(sys.argv[1]); Y1 = int(sys.argv[2]); MINH = float(sys.argv[3]) if len(sys.argv) > 3 else 70
EXPECT = int(os.environ.get("EXPECT", 0)); CH = int(os.environ.get("CH", 10)); COLOUR_THR = float(os.environ.get("COLOUR_THR", 40))
meta = json.load(open(D / "meta.json")); Y0 = int(meta["band_y0"]); W = meta["width"]; sfps = meta["fps"] / meta["stride"]
rows = [json.loads(l) for l in open(D / "dets.jsonl")]; N = len(rows)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


MASK = np.load(os.environ["PITCH_MASK"]) if os.environ.get("PITCH_MASK") else None       # drawn pitch zone (feet must be inside)
BIB_SHARE = float(os.environ.get("BIB_SHARE", 0.30))                                       # share of the torso that must be a strong colour (a bib); black / white / grey kit fails
FR = D / "sam2_frames"; FR.mkdir(exist_ok=True); t0 = time.time()
cap = cv2.VideoCapture(meta["video"]); cap.set(cv2.CAP_PROP_POS_FRAMES, meta["start_frame"])
for i in range(N):
    ok, im = cap.read(); cv2.imwrite(str(FR / f"{i:05d}.jpg"), im[Y0:Y1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    for _ in range(meta["stride"] - 1):
        cap.grab()


class LazyFrames:                                      # frames live on disk (a long clip would not fit in memory); a few recent ones are cached
    def __init__(self):
        self.cache = {}

    def __getitem__(self, i):
        if i not in self.cache:
            if len(self.cache) > 40:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = cv2.imread(str(FR / f"{i:05d}.jpg"))
        return self.cache[i]


frames = LazyFrames()


def bib_share(row, x):
    x1, y1, x2, y2 = [int(v) for v in x[:4]]; h, w = y2 - y1, x2 - x1
    c = frames[row][max(0, y1 - Y0 + int(.2 * h)):max(1, y1 - Y0 + int(.55 * h)), max(0, x1 + int(.2 * w)):max(1, x2 - int(.2 * w))]
    if c.size == 0:
        return 0.0
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return float(np.mean((hsv[:, 1] >= 110) & (hsv[:, 2] >= 110)))


GOALS = [[float(v) for v in g.split(",")] for g in os.environ.get("GOALS", "").split(";") if g.strip()]   # goal mouths (full-frame px): a person standing at one is a goalkeeper even without a bib
def in_goal_zone(x):
    fx, fy = (x[0] + x[2]) / 2, x[3]                                    # feet point must be IN the goal mouth (absolute px, not scaled by box height: a big near-camera spectator is not a keeper)
    return any(g[0] - 60 <= fx <= g[2] + 60 and g[1] - 40 <= fy <= g[3] + 140 for g in GOALS)


def players(row_d, row=None, edge=False):
    out = []
    for x in row_d:
        if not (x[4] >= 0.5 and x[3] - x[1] >= MINH and Y0 + 5 < x[3] <= Y1 and (edge or (x[0] > 3 and x[2] < W - 3)) and (0.18 <= (x[2] - x[0]) / (x[3] - x[1]) <= 0.8 or (edge and (x[0] <= 3 or x[2] >= W - 3) and (x[2] - x[0]) / (x[3] - x[1]) > 0.08))):
            continue
        if MASK is not None and not MASK[min(MASK.shape[0] - 1, int(x[3])), min(MASK.shape[1] - 1, int((x[0] + x[2]) / 2))]:
            continue                                         # feet outside the marked pitch
        if row is not None and bib_share(row, x) < BIB_SHARE and not in_goal_zone(x):
            continue                                         # not wearing a bib (and not a keeper at a goal)
        out.append(x[:4])
    return drop_contained(out)


def inter_min(a, b):                                   # intersection over the SMALLER box: 1.0 = one box lies completely inside the other
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / (min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9)


def drop_contained(bs):
    """a box mostly inside a bigger box is a limb / half of the same person, not another player"""
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    keep = []
    for i, b in enumerate(bs):
        if any(j != i and area(bs[j]) > area(b) and inter_min(b, bs[j]) > 0.6 for j in range(len(bs))):
            continue
        keep.append(b)
    return keep


best = None
for r in range(N):
    ps = players(rows[r]["dets"], r); mx = max([inter_min(a, b) for i, a in enumerate(ps) for b in ps[i + 1:]] or [0])
    key = (abs(len(ps) - EXPECT) if EXPECT else -len(ps), mx)
    if best is None or key < best[0]:
        best = (key, r, ps)
SEED, seeds = best[1], sorted(best[2], key=lambda b: b[0]); n = len(seeds)
print(f"seed row {SEED}: {n} players (max overlap {best[0][1]:.2f})", flush=True)
s = frames[SEED].copy()
for k, b in enumerate(seeds):
    cv2.rectangle(s, (int(b[0]), int(b[1] - Y0)), (int(b[2]), int(b[3] - Y0)), (0, 255, 255), 2); cv2.putText(s, str(k + 1), (int(b[0]), int(b[1] - Y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
cv2.imwrite(str(D / "seed.jpg"), s)


def colour(row, b):                                    # torso colour of a box on a given row, Lab (L scaled down: brightness changes a lot with sun / shadow)
    x1, y1, x2, y2 = [int(v) for v in b]; h, w = y2 - y1, x2 - x1
    c = frames[row][max(0, y1 - Y0 + int(.2 * h)):max(1, y1 - Y0 + int(.55 * h)), max(0, x1 + int(.2 * w)):max(1, x2 - int(.2 * w))]
    if c.size == 0:
        return None
    L, a, bb = cv2.cvtColor(np.uint8([[np.median(c.reshape(-1, 3), 0)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return np.array([0.3 * L, a - 128, bb - 128])


ref = {oi: colour(SEED, b) for oi, b in enumerate(seeds)}; ref_h = {oi: b[3] - b[1] for oi, b in enumerate(seeds)}
# LATE JOINERS: a player who is out of the picture / hidden on the seed row would never be tracked. Spare SAM 2 slots are reserved now and filled
# when a bib-wearer shows up that no identity explains for two chunks in a row (SAM 2 cannot add objects after tracking has started).
pending_clean = []; SPARE = max(0, min(2, EXPECT - n)) if (EXPECT and os.environ.get("SPAWN") == "1") else 0; NT = n + SPARE; live = list(range(n)); active = set(range(n)); orph = []
dev = device.pick_device(); print("device:", dev, flush=True)
pred = build_sam2_video_predictor(os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_b+.yaml"), os.environ.get("SAM2_CKPT") or device.sam2_checkpoint(), device=dev)
res, log = {}, []


def collect(fi, oids, logits):
    m = (logits > 0).cpu().numpy()[:, 0]
    for j, oi in enumerate(oids):
        if int(oi) not in active:
            continue
        ys, xs = np.where(m[j])
        if len(xs) > 20 and (ys.max() - ys.min()) >= 0.6 * MINH:      # a mask shrunk to ball / boot size is not a player any more: treat as lost
            res.setdefault(fi, {})[int(oi)] = [float(xs.min()), float(ys.min() + Y0), float(xs.max()), float(ys.max() + Y0)]
        elif int(oi) in res.get(fi, {}):
            del res[fi][int(oi)]


with torch.inference_mode(), device.autocast(dev):
    st = pred.init_state(video_path=str(FR), offload_video_to_cpu=True, offload_state_to_cpu=os.environ.get("OFFLOAD_STATE", "1") == "1")   # OFFLOAD_STATE=0 keeps SAM 2's working data on the GPU (faster; needs the memory trimming below)
    for oi, b in enumerate(seeds):
        pred.add_new_points_or_box(st, frame_idx=SEED, obj_id=oi, box=np.array([b[0], b[1] - Y0, b[2], b[3] - Y0], np.float32))
    for k_ in range(SPARE):                                  # placeholders (their masks are ignored until a player is assigned)
        pred.add_new_points_or_box(st, frame_idx=SEED, obj_id=n + k_, box=np.array([5, 5, 45, 95], np.float32))
    for SIGN in (-1, 1):                                     # backwards from the seed row to the start, then forwards to the end; both with detection anchoring
        r = SEED
        while (r > 0) if SIGN < 0 else (r < N - 1):
            last = max(0, r - CH) if SIGN < 0 else min(N - 1, r + CH)
            for fi, oids, lg in pred.propagate_in_video(st, start_frame_idx=r, max_frame_num_to_track=abs(last - r), reverse=SIGN < 0):
                collect(fi, oids, lg)
            for oi in pending_clean:                                     # the placeholder prompt of a spare slot must not stay in its memory
                try:
                    st["output_dict_per_obj"][st["obj_id_to_idx"][oi]]["cond_frame_outputs"].pop(SEED, None)
                except Exception as e_:
                    print("  placeholder cleanup failed:", repr(e_)[:80], flush=True)
            pending_clean = []
            dets = players(rows[last]["dets"], last, edge=True); now = res.get(last, {}); claimed = set(); fix = {}
            for oi, b in now.items():
                if dets:
                    j = max(range(len(dets)), key=lambda j: iou(b, dets[j]))
                    if iou(b, dets[j]) >= 0.5:
                        claimed.add(j)
            for oi, b in now.items():                                    # drifted: on no detection
                if dets and max(iou(b, d) for d in dets) < 0.3:
                    cand = [(iou(b, dets[j]), j) for j in range(len(dets)) if j not in claimed and iou(b, dets[j]) > 0.05]
                    if cand:
                        v, j = max(cand); fix[oi] = dets[j]; claimed.add(j); log.append((last, oi, "drift->detection"))
            keys_ = list(now)                                            # MERGED: two identities on one body -> the one that fits his reference colour worse is sent to another detection
            for ai, a_ in enumerate(keys_):
                for b_ in keys_[ai + 1:]:
                    if a_ in fix or b_ in fix or iou(now[a_], now[b_]) <= 0.6:
                        continue
                    def cd(o):
                        c_ = colour(last, now[o])
                        return 99.0 if (c_ is None or ref[o] is None) else float(np.linalg.norm(c_ - ref[o])) + 25 * abs(np.log(max(now[o][3] - now[o][1], 1) / ref_h[o]))
                    loser = a_ if cd(a_) > cd(b_) else b_
                    prev = res.get(r, {}).get(loser); cand = []
                    for j, d in enumerate(dets):
                        if j in claimed or any(iou(bx, d) > 0.3 for k2, bx in now.items() if k2 != loser):
                            continue
                        c = colour(last, d); h = d[3] - d[1]
                        if c is None or ref[loser] is None:
                            continue
                        dd = float(np.linalg.norm(c - ref[loser])) + 25 * abs(np.log(h / ref_h[loser]))
                        if prev is not None:
                            dd += 20 * float(np.hypot((d[0] + d[2]) / 2 - (prev[0] + prev[2]) / 2, d[3] - prev[3])) / max(prev[3] - prev[1], 40)
                        cand.append((dd, j))
                    if cand and min(cand)[0] < 2.0 * COLOUR_THR:
                        dd, j = min(cand); fix[loser] = dets[j]; claimed.add(j); log.append((last, loser, f"merged -> re-attached (dist {dd:.0f})"))
            for oi in live:                                              # lost: no mask on this row
                if oi in now or oi in fix:
                    continue
                cand = []
                for j, d in enumerate(dets):
                    if j in claimed or any(iou(b, d) > 0.3 for b in now.values()):
                        continue
                    c = colour(last, d); h = d[3] - d[1]
                    if c is None or ref[oi] is None:
                        continue
                    dist = float(np.linalg.norm(c - ref[oi])) + 25 * abs(np.log(h / ref_h[oi]))
                    cand.append((dist, j))
                if cand and min(cand)[0] < COLOUR_THR:
                    dist, j = min(cand); fix[oi] = dets[j]; claimed.add(j); log.append((last, oi, f"re-attached (dist {dist:.0f})"))
            spawned_now = []
            if SIGN > 0 and len(live) < NT:                              # a bib-wearer nobody explains, seen in two consecutive chunks -> a new player takes a spare slot
                cur = [d for d in dets if not any(iou(bx, d) > 0.3 for bx in now.values()) and not any(iou(d, f_) > 0.3 for f_ in fix.values())]
                cur = [d for d in cur if not any(iou(d, rr_[:4]) > 0.3 for rr_ in [])]
                nxt_orph = []
                for d in cur:
                    hh_ = max(d[3] - d[1], 40.0)
                    near_ = [o_[1] for o_ in orph if np.hypot((o_[0][0] + o_[0][2]) / 2 - (d[0] + d[2]) / 2, o_[0][3] - d[3]) < 1.2 * hh_]
                    nxt_orph.append((d, 1 + max(near_ or [0])))
                for d, streak in sorted(nxt_orph, key=lambda q: -q[1]):
                    if streak >= 2 and len(live) < NT:
                        try:
                            oi = len(live); active.add(oi); live.append(oi); fix[oi] = d
                            ref[oi] = colour(last, d); ref_h[oi] = d[3] - d[1]; log.append((last, oi, "new player"))
                            spawned_now.append(oi)
                        except Exception as e_:
                            print("  spawn failed:", repr(e_)[:100], flush=True)
                orph = [(d, k_) for d, k_ in nxt_orph if k_ < 2]
            for oi, d in fix.items():
                pred.add_new_points_or_box(st, frame_idx=last, obj_id=oi, box=np.array([d[0], d[1] - Y0, d[2], d[3] - Y0], np.float32))
            pending_clean += spawned_now                                 # (cleaned after the NEXT propagate: only then does the new prompt count as a conditioning frame)
            # memory: SAM 2 keeps every past frame's features in RAM (a long clip eventually runs the laptop out of memory); it only ever needs the last few frames
            def _trim(d, keep_from):
                for k_ in [k_ for k_ in d if (k_ < keep_from if SIGN > 0 else k_ > keep_from)]:
                    del d[k_]
            if "output_dict" in st:                              # older SAM 2 versions keep one shared dict as well; this one only keeps one per object
                _trim(st["output_dict"]["non_cond_frame_outputs"], last - 30 * SIGN)
            for od_ in st["output_dict_per_obj"].values():
                _trim(od_["non_cond_frame_outputs"], last - 30 * SIGN)
            if last % 50 < CH:
                print(f"  {'back' if SIGN < 0 else 'row'} {last}/{N} ({time.time() - t0:.0f}s), fixes so far {len(log)}", flush=True)
            r = last
print(f"tracking done ({time.time() - t0:.0f}s); {len(log)} corrections", flush=True)
json.dump({"seed_row": SEED, "tracks": {str(r): {str(o): b for o, b in d.items()} for r, d in res.items()}, "corrections": log}, open(D / "sam2_tracks.json", "w"))
ids = {str(oi): dict(label=f"N{oi + 1}", team="X", role="GK" if (oi < n and in_goal_zone(seeds[oi]) and bib_share(SEED, seeds[oi]) < BIB_SHARE) else "P", rows={str(r): res[r][oi] + [0] for r in sorted(res) if oi in res[r]}) for oi in live}
json.dump(ids, open(D / "identities.json", "w"))
rep = [f"{n} players seeded on row {SEED} (+{len(live) - n} joined later); {N} rows ({N / sfps:.0f} s); {len(log)} corrections ({sum('re-att' in c[2] for c in log)} re-attached, {sum('drift' in c[2] for c in log)} pulled back)"]
for oi in live:
    seq = [(r, res[r][oi]) for r in sorted(res) if oi in res[r]]; jumps = 0
    for (r0, b0), (r1, b1) in zip(seq, seq[1:]):
        if r1 - r0 <= 2:
            h = b0[3] - b0[1]; jumps += np.hypot((b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2, b0[3] - b1[3]) > 1.2 * h
    rep.append(f"  N{oi + 1}: tracked on {len(seq)}/{N} rows, teleports {jumps}")
open(D / "sam2_track_report.txt", "w").write("\n".join(rep)); print("\n".join(rep))
