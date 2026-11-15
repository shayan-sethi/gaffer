#!/usr/bin/env python3
"""
Where is the ball when nobody can see it?  Particle filter with three modes (the 'multi-mode' idea used in the soccer-tracking literature):
  FLIGHT      free ball: moves in a line and slows down (turf friction); it can only change direction by being kicked
  POSSESSION  the ball is at one player's feet and goes where he goes; a kick sends it into FLIGHT (random speed / direction)
  OUT         the ball left the picture (or the playing area); it stays at the edge until it comes back
Observations: a clear detection pulls the particles onto it (with an outlier allowance); NO detection is also evidence:
a ball is more likely to be missed when it is at a player's feet / behind a player (miss prob high) than in open grass (miss prob low), and a ball
outside the picture is always missed. So when a group of players contests it, the probability piles up around them; the ball cannot reverse
or jump while hidden (flight is a line), and it can only change course at a player.
A second filter runs backwards in time and the two are fused, so the ball's position inside a gap uses what was seen BEFORE and AFTER it.

  python ball_infer.py <run_dir> <rows_per_second>            writes ball_infer.csv (per tick: best guess, spread, mode probabilities) and holder_prob.json
  python ball_infer.py <run_dir> <rows_per_second> test       simulated occlusions on the visible stretches: error of this filter vs 'hold last position' / 'keep going straight'
"""
import sys, json, csv, math, time
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]); RPS = float(sys.argv[2]); TEST = len(sys.argv) > 3 and sys.argv[3] == "test"
meta = json.load(open(D / "meta.json")); ids = json.load(open(D / "identities.json"))
W = float(meta["width"]); HF = float(meta["height"]); Y0 = float(meta.get("band_y0", 0))
rows = list(csv.DictReader(open(D / "ball_track.csv")))
T = np.array([float(r["t"]) for r in rows]); N = len(T); DT = float(np.median(np.diff(T)))
labels = [I["label"] for I in ids.values()]; NP = len(labels)
# player feet + height at every ball tick (linear between their own rows)
P = np.full((N, NP, 3), np.nan)
for j, I in enumerate(ids.values()):
    rr = sorted(int(r) for r in I["rows"])
    if not rr:
        continue
    tt = np.array(rr) / RPS; B = np.array([I["rows"][str(r)][:4] for r in rr], float)
    arr = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3], B[:, 3] - B[:, 1]]
    ok = (T >= tt[0] - 0.3) & (T <= tt[-1] + 0.3)
    for c in range(3):
        P[ok, j, c] = np.interp(T[ok], tt, arr[:, c])
    gaps = np.array([np.min(np.abs(tt - t)) for t in T]); P[gaps > 0.4, j, :] = np.nan        # not tracked here: not a candidate
BH = float(np.nanmedian(P[:, :, 2]))
OBS_ALL = [(float(r["x"]), float(r["y"]), float(r["conf"])) if (r["x"] != "" and r["source"] == "det") else None for r in rows]

NPART = 1500
KICK_RATE = 1.6       # kicks per second while in possession
CATCH_RATE = 6.0      # per second when a player is within CATCH_R body heights of a flying ball
CATCH_R = 0.55
SIG_AX, SIG_AY = 35.0, 25.0   # px/s of random velocity change per sqrt(s): a rolling ball keeps its course
SIGMA_V = 70.0        # px/s: how well a particle's velocity must agree with the velocity seen between two detections
FRICTION = 0.7        # 1/s speed decay of a rolling ball
SIGMA = 18.0          # detection noise, px
P_MISS_OPEN, P_MISS_PLAYER, P_MISS_POSS = 0.25, 0.65, 0.6
MISS_POW = 0.12
CELL = 40.0; GX0, GX1 = -240.0, W + 240.0; GY0, GY1 = Y0 - 120.0, HF + 120.0
NX, NY = int((GX1 - GX0) / CELL) + 1, int((GY1 - GY0) / CELL) + 1
rng = np.random.default_rng(1)


def run(obs, order, friction):
    """one filter pass over ticks in `order`; returns per-tick (grid histogram, category probabilities [flight, out, poss pid...])"""
    n = NPART
    first = next((k for k in order if obs[k] is not None), order[0])
    if obs[first] is not None:
        x = obs[first][0] + rng.normal(0, 20, n); y = obs[first][1] + rng.normal(0, 20, n)
    else:
        x = rng.uniform(0, W, n); y = rng.uniform(Y0, HF, n)
    vx = rng.normal(0, 60, n); vy = rng.normal(0, 40, n); mode = np.zeros(n, int); pid = np.full(n, -1)
    hist = [None] * N; cat = [None] * N; w = np.ones(n) / n; prev = None
    for idx, k in enumerate(order):
        dt = DT
        feet = P[k]                                           # (NP, 3)
        pres = ~np.isnan(feet[:, 0])
        # --- dynamics
        poss = mode == 1
        if poss.any():
            kick = poss & (rng.random(n) < KICK_RATE * dt)
            lost = poss & ~pres[np.clip(pid, 0, NP - 1)]
            kick |= lost & (rng.random(n) < 0.5)
            sp = BH * np.exp(rng.normal(np.log(3.0), 0.6, n)).clip(0.5, 12.0); ang = rng.uniform(0, 2 * np.pi, n)
            vx = np.where(kick, sp * np.cos(ang), vx); vy = np.where(kick, 0.5 * sp * np.sin(ang), vy); mode = np.where(kick, 0, mode)
            poss = mode == 1
            pp = np.clip(pid, 0, NP - 1)
            x = np.where(poss & pres[pp], feet[pp, 0] + rng.normal(0, 0.18, n) * feet[pp, 2], x)
            y = np.where(poss & pres[pp], feet[pp, 1] - 0.04 * feet[pp, 2] + rng.normal(0, 0.06, n) * feet[pp, 2], y)
        fl = mode == 0
        if fl.any():
            dec = math.exp(-friction * dt)
            vx = np.where(fl, vx * dec + rng.normal(0, SIG_AX * math.sqrt(dt), n), vx); vy = np.where(fl, vy * dec + rng.normal(0, SIG_AY * math.sqrt(dt), n), vy)
            x = np.where(fl, x + vx * dt, x); y = np.where(fl, y + vy * dt, y)
            if pres.any():                                    # a free ball next to a player can be picked up
                fx = feet[pres]; ii = np.where(pres)[0]
                d = np.hypot(x[:, None] - fx[None, :, 0], (y[:, None] - fx[None, :, 1])) / fx[None, :, 2]
                jmin = d.argmin(1); dmin = d[np.arange(n), jmin]
                catch = fl & (dmin < CATCH_R) & (rng.random(n) < CATCH_RATE * dt)
                mode = np.where(catch, 1, mode); pid = np.where(catch, ii[jmin], pid)
                vx = np.where(catch, 0, vx); vy = np.where(catch, 0, vy)
        out = (x < -120) | (x > W + 120) | (y > HF + 150) | (y < Y0 - 150)
        mode = np.where(out & (mode != 1), 2, mode)
        oo = mode == 2
        if oo.any():
            back = oo & (rng.random(n) < 0.4 * dt)
            x = np.where(back, np.clip(x, 20, W - 20), x); y = np.where(back, np.clip(y, Y0, HF - 20), y)
            vx = np.where(back, np.where(x < W / 2, 120.0, -120.0), vx); mode = np.where(back, 0, mode)
        # --- observation
        o = obs[k]
        if o is not None:
            d2 = (x - o[0]) ** 2 + (y - o[1]) ** 2; eps = 0.02 + 0.4 * (1 - o[2])
            like = (1 - eps) * np.exp(-0.5 * d2 / SIGMA ** 2) + eps * 1e-6
            like = np.where(mode == 2, like * 0.01, like)
            if prev is not None and 0 < abs(k - prev[0]) * dt <= 0.2:                    # two detections close in time: the ball's velocity is known, particles in flight must agree with it
                vo = np.array([o[0] - prev[1][0], o[1] - prev[1][1]]) / (abs(k - prev[0]) * dt)      # velocity along the direction this pass is travelling in time
                dv = (vx - vo[0]) ** 2 + (vy - vo[1]) ** 2
                like = np.where(mode == 0, like * (0.2 + np.exp(-0.5 * dv / SIGMA_V ** 2)), like)
                vx = np.where(mode == 0, 0.6 * vx + 0.4 * vo[0], vx); vy = np.where(mode == 0, 0.6 * vy + 0.4 * vo[1], vy)
            prev = (k, o)
        else:
            if pres.any():
                fx = feet[pres]
                dp = (np.hypot(x[:, None] - fx[None, :, 0], y[:, None] - fx[None, :, 1]) / fx[None, :, 2]).min(1)
            else:
                dp = np.full(n, 9.0)
            miss = np.where(dp < 0.7, P_MISS_PLAYER, P_MISS_OPEN)
            miss = np.where(mode == 1, P_MISS_POSS, miss); miss = np.where(mode == 2, 0.995, miss)
            like = miss ** MISS_POW                              # misses are strongly correlated in time: tempered so 50 missed frames do not count as 50 independent facts
        if o is not None:                                    # re-seed: if no particle is near a clear detection (the cloud lost the ball), put a share of them on it
            near_ = float((like > 0.3).mean())
            if near_ < 0.05:
                m_ = rng.random(n) < (0.7 if near_ < 0.005 else 0.2)
                x = np.where(m_, o[0] + rng.normal(0, 12, n), x); y = np.where(m_, o[1] + rng.normal(0, 12, n), y)
                vx = np.where(m_, rng.normal(0, 150, n), vx); vy = np.where(m_, rng.normal(0, 90, n), vy); mode = np.where(m_, 0, mode)
                like = np.where(m_, 1.0, like * 0.2)
        w = w * like + 1e-30; w /= w.sum()
        # --- store the posterior before resampling
        gi = np.clip(((x - GX0) / CELL).astype(int), 0, NX - 1); gj = np.clip(((y - GY0) / CELL).astype(int), 0, NY - 1)
        h = np.zeros((NX, NY)); np.add.at(h, (gi, gj), w); hist[k] = h
        c = np.zeros(2 + NP); c[0] = w[mode == 0].sum(); c[1] = w[mode == 2].sum()
        pm = mode == 1
        if pm.any():
            np.add.at(c, 2 + pid[pm], w[pm])
        cat[k] = c
        if 1.0 / np.sum(w ** 2) < n / 2:                      # resample
            u = (rng.random() + np.arange(n)) / n; ix = np.minimum(np.searchsorted(np.cumsum(w), u), n - 1)
            x, y, vx, vy, mode, pid = x[ix], y[ix], vx[ix], vy[ix], mode[ix], pid[ix]; w = np.ones(n) / n
    return hist, cat


def infer(obs):
    hf, cf = run(obs, list(range(N)), FRICTION)
    hb, cb = run(obs, list(range(N - 1, -1, -1)), FRICTION * 0.5)
    pos, spread, cats = [], [], []
    for k in range(N):
        h = hf[k] * hb[k] + 1e-9 * hf[k] + 1e-9 * hb[k]; h /= h.sum()       # fuse the forward and backward beliefs
        gx = (np.arange(NX) + 0.5) * CELL + GX0; gy = (np.arange(NY) + 0.5) * CELL + GY0
        mx = float((h.sum(1) * gx).sum()); my = float((h.sum(0) * gy).sum())
        i, j = np.unravel_index(h.argmax(), h.shape)
        sd = float(math.sqrt(((h.sum(1) * (gx - mx) ** 2).sum() + (h.sum(0) * (gy - my) ** 2).sum())))
        pos.append((float(gx[i]), float(gy[j]), mx, my)); spread.append(sd)
        c = cf[k] * cb[k] + 1e-12; cats.append(c / c.sum())
    return pos, spread, cats


if not TEST:
    t0 = time.time(); pos, spread, cats = infer(OBS_ALL)
    with open(D / "ball_infer.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["t", "seen", "x", "y", "mean_x", "mean_y", "spread_px", "p_flight", "p_out", "best_holder", "p_holder"])
        for k in range(N):
            c = cats[k]; hp = c[2:]; b = int(hp.argmax()) if NP else -1
            wr.writerow([round(T[k], 3), int(OBS_ALL[k] is not None), round(pos[k][0], 1), round(pos[k][1], 1), round(pos[k][2], 1), round(pos[k][3], 1), round(spread[k], 1),
                         round(float(c[0]), 3), round(float(c[1]), 3), labels[b] if (NP and hp[b] > 0.05) else "", round(float(hp[b]), 3) if NP else 0])
    json.dump(dict(labels=labels, t=[round(float(t), 3) for t in T], p=[[round(float(v), 3) for v in c[2:]] for c in cats]), open(D / "holder_prob.json", "w"))
    print(f"wrote {D / 'ball_infer.csv'} ({time.time() - t0:.0f}s)")
else:
    # simulated occlusion: pick runs where the ball is clearly seen, hide the middle, compare the guesses with what was seen
    vis = np.array([o is not None for o in OBS_ALL]); trials = []
    for g_s in (0.6, 1.2, 2.0):
        g = int(g_s / DT); cand = []
        for a in range(0, N - g - 30, 15):
            seg = vis[a:a + g + 30]
            if seg.mean() > 0.85 and vis[a + 10:a + 12].all() and vis[a + 10 + g:a + 12 + g].all():
                cand.append(a)
        rng2 = np.random.default_rng(g)
        for a in rng2.choice(cand, size=min(14, len(cand)), replace=False) if cand else []:
            trials.append((g_s, int(a)))
    print(f"{len(trials)} simulated occlusions; body height {BH:.0f} px")
    res = {"filter": [], "filter_map": [], "hold": [], "straight": []}; by = {}; hard = {n: [] for n in res}; easy = {n: [] for n in res}
    for g_s, a in trials:
        g = int(g_s / DT); obs = list(OBS_ALL)
        for k in range(a + 11, a + 11 + g):
            obs[k] = None
        pos, spread, cats = infer(obs)
        k0 = a + 10; v = np.array([OBS_ALL[k0][0] - OBS_ALL[k0 - 4][0], OBS_ALL[k0][1] - OBS_ALL[k0 - 4][1]]) / (4 * DT)
        tr = {n: [] for n in res}
        for k in range(a + 11, a + 11 + g):
            if OBS_ALL[k] is None:
                continue
            tru = np.array(OBS_ALL[k][:2]); frac = (k - k0) * DT
            f = np.array(pos[k][2:4]); hold = np.array(OBS_ALL[k0][:2])
            dec = (1 - math.exp(-FRICTION * frac)) / FRICTION; st = hold + v * dec
            for name, p_ in (("filter", f), ("filter_map", np.array(pos[k][:2])), ("hold", hold), ("straight", st)):
                e = float(np.linalg.norm(p_ - tru) / BH); res[name].append(e); by.setdefault((g_s, name), []).append(e); tr[name].append(e)
        if tr['straight']:
            (hard if np.mean(tr['straight']) > 0.5 else easy)['straight'].append(0) if False else None
            tgt = hard if np.mean(tr['straight']) > 0.5 else easy
            for n_ in res:
                tgt[n_].extend(tr[n_])
    print("error (body heights) over all hidden ticks:   median   mean   share within 1.5 BH")
    for name in res:
        e = np.array(res[name]); print(f"  {name:<9} {np.median(e):6.2f} {e.mean():6.2f} {np.mean(e < 1.5):8.0%}")
    print("by hidden length (median error in body heights):")
    for g_s in (0.6, 1.2, 2.0):
        print(f"  {g_s:3.1f}s  " + "   ".join(f"{n} {np.median(by[(g_s, n)]):.2f}" for n in res if (g_s, n) in by))

    for title, grp in (("HARD windows (the ball turned / stopped / was kicked while hidden: 'straight' is off by > 0.5 body heights)", hard), ("EASY windows (ball kept rolling straight)", easy)):
        if grp["filter"]:
            print(title + f"  [{len(grp['filter'])} hidden ticks]")
            for n_ in grp:
                e = np.array(grp[n_]); print(f"  {n_:<11} median {np.median(e):5.2f}   mean {e.mean():5.2f}   within 1.5 BH {np.mean(e < 1.5):4.0%}")
