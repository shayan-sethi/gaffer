#!/usr/bin/env python3
"""Where is the ball when it is hidden, given the players? Hide gaps in confirmed ball tracks, predict the ball from the
last/next known ball + the tracked players, compare: linear interpolation, nearest-player-feet, learned set-transformer.
  python ball_context_model.py [epochs=80]    (train on older Eltham runs, val=fresh_3100, test=pod2530 clip, held out)"""
import sys, json, csv, bisect, random, collections
import numpy as np, torch, torch.nn as nn
from pathlib import Path
RUNS = Path(__file__).resolve().parents[1] / ".local_data" / "runs"; EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 80
import os
L1 = os.environ.get('LOSS') == 'l1'; LR = float(os.environ.get('LR', 2e-3))
HOLD = (63200, 65550); MAXP = 16; FPS = 25
TRAIN = ["bibs_1668", "fast_1668", "final_2104", "first30_v2", "fresh_1050", "fresh_1200", "full_576", "long_150s", "merge_1668", "norm_1923", "rand_717", "rand_717_gk"]
VAL = ["fresh_3100"]; TEST = ["pod2530/out2530"]

def load_run(name):
    d = RUNS / name; m = json.load(open(d / "meta.json")); st, sd = int(m["start_frame"]), int(m["stride"]); ids = json.load(open(d / "identities.json"))
    P = []
    for I in ids.values():
        fr = np.array(sorted(int(k) for k in I["rows"])); b = np.array([I["rows"][str(k)][:4] for k in fr], float)
        P.append((st + fr * sd, b))
    det = {}
    for r in csv.DictReader(open(d / "ball_track.csv")):
        if r["source"] == "det" and r["x"] != "" and float(r["conf"]) >= 0.6:
            f = st + int(round(float(r["t"]) * FPS))
            if not (HOLD[0] <= f <= HOLD[1]) or name.startswith("pod2530"): det[f] = (float(r["x"]), float(r["y"]))
    return P, det, sd

def players_at(P, sd, f):
    out = []
    for F, B in P:
        if f < F[0] or f > F[-1] or np.min(np.abs(F - f)) > 2 * sd: continue
        bx = [np.interp(f, F, B[:, k]) for k in range(4)]; fx, fy, h = (bx[0] + bx[2]) / 2, bx[3], bx[3] - bx[1]
        def foot(g): return ((np.interp(g, F, B[:, 0]) + np.interp(g, F, B[:, 2])) / 2, np.interp(g, F, B[:, 3]))
        (x0, y0), (x1, y1) = foot(f - 4), foot(f + 4); out.append((fx, fy, h, (x1 - x0) / 8, (y1 - y0) / 8))
    return np.array(out, np.float32).reshape(-1, 5)

class Data:
    def __init__(self, names):
        self.runs = []
        for n in names:
            P, det, sd = load_run(n); fs = sorted(det); pl = {f: players_at(P, sd, f) for f in fs}
            self.runs.append((det, fs, pl))
        self.index = [(i, f) for i, (det, fs, pl) in enumerate(self.runs) for f in fs if len(pl[f]) >= 3]
    def draw(self, i, f, rng):
        det, fs, pl = self.runs[i]
        ca = fs[bisect.bisect_left(fs, f - 100):bisect.bisect_right(fs, f - 10)]
        if not ca: return None
        a = rng.choice(ca); cb = fs[bisect.bisect_left(fs, f + 10):bisect.bisect_right(fs, f + 100)]
        b = rng.choice(cb) if cb and rng.random() < 0.7 else None
        return a, b
    def sample(self, i, f, a, b):
        det, fs, pl = self.runs[i]; pa = np.array(det[a]); tgt = np.array(det[f]); P = pl[f]
        ref = pa + (np.array(det[b]) - pa) * (f - a) / (b - a) if b else pa
        S = float(np.clip(np.median(P[:, 2]), 60, 400)); toks = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 1.]]   # query token
        toks.append([*((pa - ref) / S), 0, 0, 0, (f - a) / FPS, 0, 1., 0, 0])
        if b: toks.append([*((np.array(det[b]) - ref) / S), 0, 0, 0, (b - f) / FPS, 0, 0, 1., 0])
        for p in P[np.argsort(np.hypot(P[:, 0] - ref[0], P[:, 1] - ref[1]))][:MAXP - 3]:
            toks.append([(p[0] - ref[0]) / S, (p[1] - ref[1]) / S, p[2] / S, p[3] * 8 / S, p[4] * 8 / S, 0, 0, 0, 1., 0])
        return np.array(toks, np.float32), ((tgt - ref) / S).astype(np.float32), ref, S, P

def collate(items):
    n = max(len(t[0]) for t in items); x = np.zeros((len(items), n, 10), np.float32); m = np.ones((len(items), n), bool)
    for k, t in enumerate(items): x[k, :len(t[0])] = t[0]; m[k, :len(t[0])] = False
    return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(np.stack([t[1] for t in items]))

class Net(nn.Module):
    def __init__(s, d=64):
        super().__init__(); s.inp = nn.Linear(10, d); s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True), 2); s.out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 3))
    def forward(s, x, m): return s.out(s.enc(s.inp(x), src_key_padding_mask=m)[:, 0])
def nll(o, y):
    if L1: return (o[:, :2] - y).abs().sum(1).mean() + 0.0 * o[:, 2].sum()
    lv = o[:, 2].clamp(-6, 3); return (0.5 * ((o[:, :2] - y) ** 2).sum(1) / torch.exp(lv) + lv).mean()

def fixed_eval_set(D, draws=3, seed=1):
    rng = random.Random(seed); out = []
    for i, f in D.index:
        for _ in range(draws):
            g = D.draw(i, f, rng)
            if g: out.append((i, f, g[0], g[1]))
    return out

def evaluate(D, es, net=None):
    rows = []
    for i, f, a, b in es:
        x, y, ref, S, P = D.sample(i, f, a, b); det = D.runs[i][0]; tgt = np.array(det[f])
        nn_p = P[np.argmin(np.hypot(P[:, 0] - ref[0], P[:, 1] - ref[1]))]; nn_est = np.array([nn_p[0], nn_p[1] - 0.15 * nn_p[2]])
        r = dict(gap=(f - a) / FPS, hasb=b is not None, interp=np.hypot(*(ref - tgt)), near=np.hypot(*(nn_est - tgt)))
        if net is not None:
            with torch.no_grad(): o = net(*collate([(x, y)])[:2])[0].numpy()
            r["model"] = np.hypot(*(ref + o[:2] * S - tgt)); r["sigma"] = float(np.exp(0.5 * np.clip(o[2], -6, 3)) * S)
        rows.append(r)
    return rows

def report(rows, title):
    print(f"\n== {title}  ({len(rows)} hidden-gap samples)")
    def line(name, sel):
        rr = [r for r in rows if sel(r)]
        if not rr: return
        s = f"{name:26s} n={len(rr):5d} "
        for k in ("interp", "near", "model"):
            if k in rr[0]: e = np.array([r[k] for r in rr]); s += f"| {k}: median {np.median(e):5.0f}px  <=25px {100 * np.mean(e <= 25):3.0f}%  <=60px {100 * np.mean(e <= 60):3.0f}% "
        print(s)
    line("all", lambda r: True); line("gap < 1 s", lambda r: r["gap"] < 1); line("gap 1-2.5 s", lambda r: 1 <= r["gap"] < 2.5); line("gap >= 2.5 s", lambda r: r["gap"] >= 2.5)
    line("next ball known", lambda r: r["hasb"]); line("next ball unknown", lambda r: not r["hasb"])
    if "sigma" in rows[0]:
        for lo, hi in ((0, 30), (30, 60), (60, 120), (120, 1e9)):
            rr = [r for r in rows if lo <= r["sigma"] < hi]
            if rr: print(f"  predicted spread {lo:>3}-{min(hi, 999):<3}px: n={len(rr):5d}  model within 25 px {100 * np.mean([r['model'] <= 25 for r in rr]):3.0f}%  within 60 px {100 * np.mean([r['model'] <= 60 for r in rr]):3.0f}%")

if __name__ == "__main__":
    tr, va, te = Data(TRAIN), Data(VAL), Data(TEST); print("samples (frames with >=3 players):", len(tr.index), len(va.index), len(te.index), flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4)
    ves = fixed_eval_set(va, 2); rng = random.Random(0); best = (1e9, None)
    for ep in range(1, EPOCHS + 1):
        net.train(); idx = tr.index[:]; rng.shuffle(idx); tot = n = 0
        for k in range(0, len(idx), 64):
            items = []
            for i, f in idx[k:k + 64]:
                g = tr.draw(i, f, rng)
                if g: x, y, *_ = tr.sample(i, f, *g); items.append((x, y))
            if not items: continue
            x, m, y = [t.to(dev) for t in collate(items)]; loss = nll(net(x, m), y); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); n += 1
        if ep % 5 == 0 or ep == 1:
            net.eval(); net.cpu(); e = np.median([r["model"] for r in evaluate(va, ves, net)]); net.to(dev)
            print(f"epoch {ep}: train nll {tot / n:.3f}  val median error {e:.0f}px", flush=True)
            if e < best[0]: best = (e, {k: v.cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1]); net.cpu().eval(); torch.save(best[1], RUNS.parent / "ball_context_best.pt")
    report(evaluate(va, ves, net), "VALIDATION (fresh_3100)"); report(evaluate(te, fixed_eval_set(te, 3, 2), net), "TEST: held-out Eltham clip (pod2530)")
