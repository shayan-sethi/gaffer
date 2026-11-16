#!/usr/bin/env python3
"""
Synthetic OCCLUDED-ball training labels: no hand labelling, built the same way as ball_verifier_data.py / ball_scale_labels.py.

The ball model has never seen a ball buried in a crowd (a goalmouth scramble): ball_hi.jsonl comes back with ZERO candidates there,
not just low-confidence ones. We can't wait for that to happen on camera and hand-label it - instead we manufacture it:
  1. pull real LEG/BOOT crops from existing identities.json tracks (a player's bounding box, lower third) - real turf, real lighting,
     real leg shapes, already known (no drawing required: the box comes from SAM 2 + the dormant/late-player work already in the pipeline).
  2. take an existing CLEAN ball label (ball_scale_labels.py output: box is already known and trusted) and paste one or two leg crops
     over part of it, feathered so the paste edge isn't a giveaway seam. The label stays the ball's full original box - the point is to
     teach the model "the ball is still there" when most of it is covered, exactly like a real occlusion dataset does.
  3. write a new labels dir in the same format ball_train_scale.py already reads (raw/*.jpg + labels.json), so no changes are
     needed downstream - plus a contact sheet to check by eye before spending any GPU time on a retrain.

  python ball_occlusion_labels.py <clean_labels_dir> <out_dir> [<run_dir> ...legs from here...] [n_per_label=2]
"""
import sys, json, random, shutil
from pathlib import Path
import numpy as np, cv2

L = Path(sys.argv[1]); OUT = Path(sys.argv[2])
run_dirs = [Path(a) for a in sys.argv[3:] if not a.isdigit()]
N_PER = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 2
rng = np.random.default_rng(0)
(OUT / "raw").mkdir(parents=True, exist_ok=True)

# ---- 1. pull leg/boot patches from real tracked players (no masks needed: a rectangular lower-third crop of a known player box
# already looks like "leg + turf", which is what a real occlusion looks like from this camera angle) ----
legs = []
for D in run_dirs:
    meta = json.load(open(D / "meta.json")); ids = json.load(open(D / "identities.json"))
    cap = cv2.VideoCapture(meta["video"]); fps = meta["fps"]; stride = meta["stride"]; first = meta["start_frame"]
    rows_by_player = [(k, I) for k, I in ids.items()]
    picks = rng.choice(len(rows_by_player), size=min(40, len(rows_by_player) * 3), replace=True)
    for k_ in picks:
        key, I = rows_by_player[k_]
        if not I["rows"]:
            continue
        row = random.choice(list(I["rows"].keys())); b = I["rows"][row]
        h = b[3] - b[1]
        if h < 40:
            continue
        x1, y1, x2, y2 = b[0], b[1] + 0.62 * h, b[2], b[3]              # lower ~38% of the player's box: leg + boot, usually against turf
        frame = first + int(row) * stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame); ok, im = cap.read()
        if not ok:
            continue
        crop = im[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
        if crop.size and crop.shape[0] >= 12 and crop.shape[1] >= 8:
            legs.append(crop)
    cap.release()
print(f"{len(legs)} leg/boot patches pulled from {len(run_dirs)} run dir(s)", flush=True)
if not legs:
    sys.exit("no leg patches found - check the run dirs have identities.json and a readable video")


def paste_occluder(img, box, patch):
    """Paste `patch` so it covers part of `box` (and usually spills beyond it, like a real leg does), feathered at the edges."""
    x1, y1, x2, y2 = box; bw, bh = x2 - x1, y2 - y1; bd = max(bw, bh)
    scale = rng.uniform(1.3, 3.2) * bd / max(patch.shape[1], patch.shape[0])          # a leg is bigger than the ball
    pw, ph = max(1, int(patch.shape[1] * scale)), max(1, int(patch.shape[0] * scale))
    p = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_AREA)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2                                             # patch centre lands near the ball, offset so coverage varies
    ox = cx + rng.uniform(-0.6, 0.6) * bd - pw / 2; oy = cy + rng.uniform(-0.6, 0.6) * bd - ph / 2
    ox, oy = int(np.clip(ox, -pw * 0.3, img.shape[1] - pw * 0.7)), int(np.clip(oy, -ph * 0.3, img.shape[0] - ph * 0.7))
    x0d, y0d = max(0, ox), max(0, oy); x1d, y1d = min(img.shape[1], ox + pw), min(img.shape[0], oy + ph)
    if x1d <= x0d or y1d <= y0d:
        return img, 0.0
    px0, py0 = x0d - ox, y0d - oy; ptile = p[py0:py0 + (y1d - y0d), px0:px0 + (x1d - x0d)]
    mask = np.ones(ptile.shape[:2], np.float32)
    fe = max(2, int(0.12 * min(ptile.shape[:2])))
    mask = cv2.GaussianBlur(cv2.copyMakeBorder(mask, fe, fe, fe, fe, cv2.BORDER_CONSTANT, value=0), (fe * 2 + 1,) * 2, 0)[fe:-fe or None, fe:-fe or None]
    region = img[y0d:y1d, x0d:x1d].astype(np.float32); m3 = mask[..., None]
    img[y0d:y1d, x0d:x1d] = (region * (1 - m3) + ptile.astype(np.float32) * m3).astype(np.uint8)
    # how much of the BALL's own box this patch actually covers (for the contact sheet / sanity check)
    ix0, iy0 = max(x0d, x1), max(y0d, y1); ix1, iy1 = min(x1d, x2), min(y1d, y2)
    cover = max(0, ix1 - ix0) * max(0, iy1 - iy0) / max(1.0, bw * bh)
    return img, cover


labels = json.load(open(L / "labels.json")); out_labels = []; sheet = []
for lab in labels:
    im0 = cv2.imread(str(L / "raw" / f"{lab['i']:04d}.jpg"))
    if im0 is None:
        continue
    for v in range(N_PER):
        im = im0.copy(); n_leg = 1 if rng.random() < 0.6 else 2; cov = 0.0
        for _ in range(n_leg):
            patch = legs[rng.integers(len(legs))]
            im, c = paste_occluder(im, lab["box"], patch); cov = max(cov, c)
        if cov < 0.15:                                      # didn't actually occlude much of the ball - not a useful example, skip
            continue
        i = len(out_labels)
        cv2.imwrite(str(OUT / "raw" / f"{i:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        out_labels.append(dict(lab, i=i, occluded=True, cover=round(float(cov), 2), src_label=lab["i"]))
        if len(sheet) < 48:
            sheet.append((im, lab["box"]))

json.dump(out_labels, open(OUT / "labels.json", "w"), indent=1)
print(f"{len(out_labels)} synthetic occluded labels written to {OUT}", flush=True)

# contact sheet so this gets checked by eye before any training time is spent on it
if sheet:
    cell = 180; cols = 8; rows_ = (len(sheet) + cols - 1) // cols
    grid = np.full((rows_ * cell, cols * cell, 3), 30, np.uint8)
    for k, (im, box) in enumerate(sheet):
        x1, y1, x2, y2 = [int(v) for v in box]; bd = max(x2 - x1, y2 - y1); cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        half = int(bd * 4) + 20
        x0, y0 = max(0, cx - half), max(0, cy - half); x1c, y1c = min(im.shape[1], cx + half), min(im.shape[0], cy + half)
        c = im[y0:y1c, x0:x1c].copy()
        cv2.rectangle(c, (x1 - x0, y1 - y0), (x2 - x0, y2 - y0), (0, 255, 0), 1)
        c = cv2.resize(c, (cell, cell))
        r, co = divmod(k, cols); grid[r * cell:(r + 1) * cell, co * cell:(co + 1) * cell] = c
    cv2.imwrite(str(OUT / "sheet.jpg"), grid)
    print(f"contact sheet: {OUT / 'sheet.jpg'}  (green box = the label the model must still find)", flush=True)
