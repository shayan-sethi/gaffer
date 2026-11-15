#!/usr/bin/env python3
"""
BALL vs BOOT verifier: a tiny CNN looking at a 48x48 crop around a candidate (the crop shows the object AND its surroundings: a boot has a leg above it).
  train :  python ball_verifier.py train <data_dir> <out.pt>       data_dir has pos/ and neg/ (see ball_verifier_data.py)
  use   :  from ball_verifier import Verifier; v = Verifier("verifier.pt"); p = v.prob(frame_bgr, [x1, y1, x2, y2])   -> probability that it is the ball
"""
import sys, glob, random
import numpy as np, cv2
import torch, torch.nn as nn

S = 48


def crop(im, b):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; side = max(b[2] - b[0], b[3] - b[1]) * 2.4 + 16
    x0, y0 = int(cx - side / 2), int(cy - side / 2); x1, y1 = int(cx + side / 2), int(cy + side / 2)
    pad = max(0, -x0, -y0, x1 - im.shape[1], y1 - im.shape[0])
    if pad:
        im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REFLECT); x0 += pad; x1 += pad; y0 += pad; y1 += pad
    c = im[y0:y1, x0:x1]
    return cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA) if c.size else np.zeros((S, S, 3), np.uint8)


def make_net():
    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(3, 24), blk(24, 48), blk(48, 96), blk(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))


class Verifier:
    def __init__(self, path, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = make_net().to(self.dev); self.net.load_state_dict(torch.load(path, map_location=self.dev)); self.net.eval()

    @torch.no_grad()
    def probs(self, im, boxes):
        if not boxes:
            return []
        x = torch.from_numpy(np.stack([crop(im, b) for b in boxes])).permute(0, 3, 1, 2).float().div(255).to(self.dev)
        return torch.sigmoid(self.net(x)).squeeze(1).cpu().tolist() if len(boxes) > 1 else [float(torch.sigmoid(self.net(x)).item())]


def augment(a):
    if random.random() < 0.5:
        a = a[:, ::-1]
    if random.random() < 0.6:                                   # far-away / blurred balls: lose resolution
        m_ = random.choice([14, 18, 24, 32]); a = cv2.resize(cv2.resize(np.ascontiguousarray(a), (m_, m_), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
    a = a.astype(np.float32) * random.uniform(0.6, 1.4) + random.uniform(-25, 25)
    dx, dy = random.randint(-3, 3), random.randint(-3, 3); a = np.roll(a, (dy, dx), (0, 1))
    return np.clip(a, 0, 255).astype(np.uint8)


if __name__ == "__main__" and sys.argv[1] == "train":
    d, outp = sys.argv[2], sys.argv[3]; random.seed(0); torch.manual_seed(0)
    P = [cv2.imread(f) for f in sorted(glob.glob(d + "/pos/*.png"))]; N = [cv2.imread(f) for f in sorted(glob.glob(d + "/neg/*.png"))]
    random.shuffle(P); random.shuffle(N)
    vp, vn = int(0.2 * len(P)), int(0.2 * len(N))                      # held-out 20 %
    tr = [(a, 1) for a in P[vp:]] * 3 + [(a, 0) for a in N[vn:]]; va = [(a, 1) for a in P[:vp]] + [(a, 0) for a in N[:vn]]
    print(f"train {len(tr)} ({len(P) - vp} ball, {len(N) - vn} not-ball), held-out {len(va)}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); wpos = (len(N) - vn) / max(1, 3 * (len(P) - vp))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(wpos, 3.0), device=dev))
    best = (0, None)
    for ep in range(30):
        net.train(); random.shuffle(tr); tot = 0
        for i in range(0, len(tr), 64):
            b = tr[i:i + 64]; x = torch.from_numpy(np.stack([augment(a) for a, _ in b])).permute(0, 3, 1, 2).float().div(255).to(dev); y = torch.tensor([l for _, l in b], dtype=torch.float32, device=dev)
            loss = lossf(net(x).squeeze(1), y); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            x = torch.from_numpy(np.stack([a for a, _ in va])).permute(0, 3, 1, 2).float().div(255).to(dev); p = torch.sigmoid(net(x)).squeeze(1).cpu().numpy(); y = np.array([l for _, l in va])
        acc_pos = float((p[y == 1] > 0.5).mean()); acc_neg = float((p[y == 0] < 0.5).mean()); score = 0.5 * (acc_pos + acc_neg)
        if score > best[0]:
            best = (score, {k: v.clone() for k, v in net.state_dict().items()}); print(f"epoch {ep:2d} loss {tot / len(tr):.3f}  held-out: ball kept {acc_pos:.0%}, boots rejected {acc_neg:.0%}", flush=True)
    torch.save(best[1], outp); print("saved", outp, f"best balanced held-out accuracy {best[0]:.0%}")
