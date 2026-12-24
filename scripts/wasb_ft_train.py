#!/usr/bin/env python3
"""Fine-tune the pretrained WASB soccer HRNet on our auto-labelled tiles (wasb_ft_data.py).
  python wasb_ft_train.py <data_dir> <out_dir> [epochs=8] [batch=4] [lr=1e-4]"""
import sys, json, time, importlib.util, random
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, torch
from pathlib import Path
from omegaconf import OmegaConf
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); EP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
BS = int(sys.argv[4]) if len(sys.argv) > 4 else 4; LR = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4
OUT.mkdir(parents=True, exist_ok=True)
EXT = Path(__file__).resolve().parents[1] / ".local_data" / "ext"; SRC = str(EXT / "wasb_src" / "src"); W0 = str(EXT / "wasb_weights" / "wasb_soccer_best.pth.tar")
spec = importlib.util.spec_from_file_location("hrnet", SRC + "/models/hrnet.py"); hr = importlib.util.module_from_spec(spec); spec.loader.exec_module(hr)
m = hr.HRNet(OmegaConf.load(SRC + "/configs/model/wasb.yaml")); m.load_state_dict(torch.load(W0, map_location="cpu", weights_only=True)["model_state_dict"]); m = m.cuda()
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
man = json.load(open(DATA / "manifest.json")); tr = [s for s in man if s["split"] == "train"]; va = [s for s in man if s["split"] == "val"]
POOL = ThreadPoolExecutor(8)
yy, xx = np.mgrid[0:288, 0:512]
def target(balls, flip):
    t = np.zeros((3, 288, 512), np.float32)
    for k, b in enumerate(balls):
        x = 511 - b[0] if flip else b[0]; y = b[1]
        t[k] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.5 ** 2))
        t[k, int(round(min(max(y, 0), 287))), int(round(min(max(x, 0), 511)))] = 1.0
    return t
CW, CH = 288, 160   # training crops (full tiles are 512x288): ~3x cheaper per step; the net is fully convolutional
def load(s, aug):
    ims = [cv2.imread(str(DATA / s["split"] / f"{s['id']}_{k}.jpg"))[:, :, ::-1].astype(np.float32) / 255. for k in range(3)]
    flip = aug and random.random() < 0.5
    if aug:
        a, b = random.uniform(0.8, 1.2), random.uniform(-0.08, 0.08); ims = [np.clip(i * a + b, 0, 1) for i in ims]
    if flip: ims = [i[:, ::-1] for i in ims]
    x = np.concatenate([((i - mean) / std).transpose(2, 0, 1) for i in ims], 0); t = target(s["ball"], flip)
    if aug:
        if s["ball"]:
            bx, by = s["ball"][1]; bx = 511 - bx if flip else bx
            lo, hi = int(max(0, bx - CW + 24)), int(min(512 - CW, bx - 24)); x0 = random.randint(lo, max(lo, hi))
            lo, hi = int(max(0, by - CH + 24)), int(min(288 - CH, by - 24)); y0 = random.randint(lo, max(lo, hi))
        else: x0, y0 = random.randint(0, 512 - CW), random.randint(0, 288 - CH)
        x0, y0 = min(max(x0, 0), 512 - CW), min(max(y0, 0), 288 - CH)
        x, t = x[:, y0:y0 + CH, x0:x0 + CW], t[:, y0:y0 + CH, x0:x0 + CW]
    return np.ascontiguousarray(x), np.ascontiguousarray(t)
def batches(ss, aug, bs):
    ss = list(ss)
    if aug: random.shuffle(ss)
    for i in range(0, len(ss) - (bs - 1 if aug else 0), bs):
        xs, ts = zip(*POOL.map(lambda s: load(s, aug), ss[i:i + bs])); yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ts)), ss[i:i + bs]
def focal(logit, t):
    p = torch.sigmoid(logit.float()).clamp(1e-4, 1 - 1e-4); pos = (t == 1).float()
    lp = -((1 - p) ** 2) * torch.log(p) * pos; ln = -((1 - t) ** 4) * (p ** 2) * torch.log(1 - p) * (1 - pos)
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)
@torch.no_grad()
def evaluate():
    m.eval(); hit = npos = tn = nneg = 0
    for x, t, ss in batches(va, False, 8):
        with torch.autocast("cuda", dtype=torch.float16): o = m(x.cuda())
        h = torch.sigmoid((o[0] if isinstance(o, dict) else o).float())[:, 1].cpu().numpy()
        for hm, s in zip(h, ss):
            if s["kind"] == "pos":
                npos += 1; my, mx = np.unravel_index(hm.argmax(), hm.shape); b = s["ball"][1]
                hit += (hm.max() >= 0.5 and np.hypot(mx - b[0], my - b[1]) <= 6)
            else: nneg += 1; tn += hm.max() < 0.5
    m.train(); return hit / max(npos, 1), tn / max(nneg, 1)
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4); scaler = torch.amp.GradScaler("cuda")
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (len(tr) // BS))
r0, s0 = evaluate(); print(f"epoch 0 (pretrained): val recall {r0:.3f}  val true-negative {s0:.3f}", flush=True); best = -1; m.train()
for ep in range(1, EP + 1):
    t0 = time.time(); tot = n = 0
    for x, t, _ in batches(tr, True, BS):
        with torch.autocast("cuda", dtype=torch.float16): o = m(x.cuda())
        loss = focal(o[0] if isinstance(o, dict) else o, t.cuda())
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item(); n += 1
        if n % 100 == 0: print(f"  step {n} loss {tot / n:.3f} ({time.time() - t0:.0f}s)", flush=True)
    r, s = evaluate(); print(f"epoch {ep}: loss {tot / n:.3f}  val recall {r:.3f}  val true-negative {s:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    if r + s > best: best = r + s; torch.save({"model_state_dict": m.state_dict(), "epoch": ep, "recall": r, "tn": s}, OUT / "wasb_ours_best.pth.tar")
print("done, best", round(best, 3))
