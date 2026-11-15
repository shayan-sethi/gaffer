#!/usr/bin/env python3
"""
Per-player movement stats and team shape from the SAM 2 identities (fixed camera, no pitch calibration needed).
  python player_stats.py <run_dir> <rows_per_second> "<goal rects>"      e.g. "190,656,440,750;2000,680,2180,784"
Writes <run_dir>/player_stats.csv, player_stats.json and player_stats.png (plan view, heatmaps, table).

HOW METRES ARE OBTAINED (no homography): the scale at a player's feet is 1.75 m / his own box height (px), smoothed over about 2 s. That is a
per-position scale, so the far side of the pitch is not measured with the near side's pixels. Limits, stated plainly:
  - walking toward / away from the camera is foreshortened, so distances are LOWER BOUNDS (sideways running is measured best);
  - the wide-angle lens bends the picture near the edges (error of the order of 10-20 %);
  - speeds come from ~6 position samples per second: top speeds are noisy, so they are capped and smoothed.
The pitch is described by the two goals: x runs from the left goal (0) to the right goal (1); depth runs from the far line (0) to the bottom of the frame (1).
"""
import sys, json, csv, math
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]); RPS = float(sys.argv[2]); GOALS = [[float(v) for v in g.split(",")] for g in sys.argv[3].split(";")] if len(sys.argv) > 3 else []
HEIGHT_M = 1.75; VMAX = 9.0
ZONES = [("standing", 0, 0.5), ("walking", 0.5, 1.94), ("jogging", 1.94, 3.89), ("running", 3.89, 5.83), ("sprinting", 5.83, 99)]
meta = json.load(open(D / "meta.json")); ids = json.load(open(D / "identities.json"))
H = int(meta["height"]); Y0F = 666.0                                   # far edge of the turf in the frame (from the pitch mask)
GX = sorted([(g[0] + g[2]) / 2 for g in GOALS]) if len(GOALS) >= 2 else [0.0, float(meta["width"])]
gx0, gx1 = GX[0], GX[-1]
nrow = max(max(int(r) for r in I["rows"]) for I in ids.values()) + 1


def smooth(a, w):
    p = np.pad(a, ((w // 2, w // 2), (0, 0)) if a.ndim == 2 else (w // 2, w // 2), mode="edge")
    return np.array([np.median(p[i:i + w], axis=0) for i in range(len(a))])


res = {}
for k, I in ids.items():
    rows = sorted(int(r) for r in I["rows"])
    if len(rows) < 8:
        continue
    B = np.array([I["rows"][str(r)][:4] for r in rows], float)
    fx = (B[:, 0] + B[:, 2]) / 2; fy = B[:, 3]; hh = B[:, 3] - B[:, 1]
    P = smooth(np.c_[fx, fy], 3)
    hs = np.clip(smooth(hh, max(3, int(2 * RPS)) | 1), 40, None)           # his own height in px over ~2 s
    sc = HEIGHT_M / hs                                                      # metres per pixel at his feet
    t = np.array(rows) / RPS
    dt = np.diff(t); good = (dt > 0) & (dt <= 0.5)                          # do not bridge long gaps
    step = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1])) * (sc[:-1] + sc[1:]) / 2
    v = np.where(good, step / np.where(good, dt, 1), np.nan)
    v = np.where(v > VMAX, np.nan, v)
    vs = np.array([np.nanmean(v[max(0, i - 2):i + 3]) if np.any(~np.isnan(v[max(0, i - 2):i + 3])) else np.nan for i in range(len(v))])
    dist = float(np.nansum(np.where(good & ~np.isnan(vs), vs * dt, 0)))
    zone = {n: float(np.nansum(np.where(good & (vs >= lo) & (vs < hi), dt, 0))) for n, lo, hi in ZONES}
    tot = sum(zone.values()) or 1.0
    xn = (P[:, 0] - gx0) / (gx1 - gx0); yn = (P[:, 1] - Y0F) / (H - Y0F)
    sprints = 0; run = 0.0; inspr = False
    for vv, d_ in zip(vs, dt):
        if not np.isnan(vv) and vv >= 5.0:
            run += d_
            if run >= 1.0 and not inspr:
                sprints += 1; inspr = True
        else:
            run = 0.0; inspr = False
    res[k] = dict(label=I["label"], team=I["team"], role=I.get("role", "P"), rows=rows, t=t, xn=xn, yn=yn, px=P, vs=vs, hs=hs,
                  seconds=float(len(rows) / RPS), dist=dist, top=float(np.nanmax(vs)) if np.any(~np.isnan(vs)) else 0.0,
                  avg=float(dist / max(t[-1] - t[0], 1e-6)), zone=zone, zone_pct={n: 100 * z / tot for n, z in zone.items()}, sprints=sprints,
                  mean_x=float(np.mean(xn)), mean_y=float(np.mean(yn)),
                  thirds=[float(np.mean(xn < 1 / 3)), float(np.mean((xn >= 1 / 3) & (xn < 2 / 3))), float(np.mean(xn >= 2 / 3))])

# team shape (goal-to-goal = 1.0 on x, far line to frame bottom = 1.0 on depth)
teams = sorted({r["team"] for r in res.values()})
shape = {}
for tm in teams:
    mem = [r for r in res.values() if r["team"] == tm]
    cx, wd, dp = [], [], []
    for row in range(nrow):
        xs, ys = [], []
        for r in mem:
            try:
                j = r["rows"].index(row)
            except ValueError:
                continue
            xs.append(r["xn"][j]); ys.append(r["yn"][j])
        if len(xs) >= 3:
            cx.append(np.mean(xs)); wd.append(max(ys) - min(ys)); dp.append(max(xs) - min(xs))
    shape[tm] = dict(centre_x=float(np.mean(cx)) if cx else None, depth=float(np.mean(dp)) if dp else None, width=float(np.mean(wd)) if wd else None, n_players=len(mem))

# distance to the closest opponent, in metres at the player's own scale
pos = {}
for k, r in res.items():
    for j, row in enumerate(r["rows"]):
        pos.setdefault(row, {})[k] = (r["px"][j], HEIGHT_M / float(r["hs"][j]))
near = {k: [] for k in res}
for row, d in pos.items():
    for k, (p, s_) in d.items():
        opp = [q for kk, (q, _) in d.items() if res[kk]["team"] != res[k]["team"]]
        if opp:
            near[k].append(min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in opp) * s_)
for k, r in res.items():
    r["near_opp_m"] = float(np.median(near[k])) if near[k] else None

out = []
for k, r in sorted(res.items(), key=lambda kv: (kv[1]["team"], kv[1]["label"])):
    out.append(dict(player=r["label"], team=r["team"], seconds_tracked=round(r["seconds"], 1), distance_m=round(r["dist"], 1), avg_speed_ms=round(r["avg"], 2),
                    top_speed_ms=round(min(r["top"], VMAX), 2), sprints=r["sprints"], **{f"pct_{n}": round(r["zone_pct"][n], 1) for n in r["zone_pct"]},
                    mean_x=round(r["mean_x"], 2), mean_depth=round(r["mean_y"], 2), pct_left_third=round(100 * r["thirds"][0]), pct_middle=round(100 * r["thirds"][1]),
                    pct_right_third=round(100 * r["thirds"][2]), nearest_opponent_m=None if r["near_opp_m"] is None else round(r["near_opp_m"], 1)))
with open(D / "player_stats.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
json.dump(dict(players=out, team_shape=shape, note="distances are lower bounds (depth movement is foreshortened); no pitch calibration"), open(D / "player_stats.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
TC = {"R": "#e8452c", "Y": "#b5b410", "T": "#4a90d9"}
ordered = sorted(res.items(), key=lambda kv: (kv[1]["team"], kv[1]["label"]))
fig = plt.figure(figsize=(16, 12)); gs = fig.add_gridspec(4, 6, height_ratios=[1.6, 0.8, 0.8, 1.6])
ax = fig.add_subplot(gs[0, :3]); ax.set_title("Movement (left goal to right goal; top = far side)")
for k, r in ordered:
    ax.plot(r["xn"], r["yn"], color=TC.get(r["team"], "gray"), alpha=0.6, lw=1); ax.text(r["xn"][0], r["yn"][0], r["label"], fontsize=7)
ax.set_xlim(-0.1, 1.1); ax.set_ylim(0.6, -0.02); ax.axvline(0, color="k", lw=1); ax.axvline(1, color="k", lw=1)
ax2 = fig.add_subplot(gs[0, 3:]); ax2.axis("off"); ax2.set_title("Team shape (average over the clip)")
ax2.text(0, 0.92, "\n".join((f"{tm}:  {s['n_players']} players   centre x {s['centre_x']:.2f} (0 = left goal, 1 = right)   spread along pitch {s['depth']:.2f}   spread across {s['width']:.2f}"
                              if s["centre_x"] is not None else f"{tm}: fewer than 3 players visible together") for tm, s in shape.items()), va="top", fontsize=9)
ax2.text(0, 0.55, "Distances are lower bounds (no pitch calibration; moving toward / away from the camera is foreshortened).\nSpeeds are smoothed from ~6 samples per second, top speeds are noisy.\nHeatmaps below: brighter = more time spent there.", va="top", fontsize=8)
for i, (k, r) in enumerate(ordered[:12]):
    a = fig.add_subplot(gs[1 + i // 6, i % 6])
    hm, _, _ = np.histogram2d(r["xn"], r["yn"], bins=(24, 8), range=[[0, 1], [0, 0.55]]); a.imshow(hm.T, cmap="hot", extent=[0, 1, 0.55, 0], aspect="auto")
    a.set_title(r["label"], color=TC.get(r["team"], "k"), fontsize=9); a.set_xticks([]); a.set_yticks([])
axt = fig.add_subplot(gs[3, :]); axt.axis("off")
cols = ["player", "seconds_tracked", "distance_m", "avg_speed_ms", "top_speed_ms", "sprints", "pct_standing", "pct_walking", "pct_jogging", "pct_running", "pct_sprinting", "pct_left_third", "pct_middle", "pct_right_third", "nearest_opponent_m"]
tb = axt.table(cellText=[[str(o[c]) for c in cols] for o in out], colLabels=cols, loc="center"); tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 1.2)
fig.suptitle(f"Player stats: {nrow / RPS:.0f} s clip", fontsize=12)
fig.savefig(D / "player_stats.png", dpi=110, bbox_inches="tight")
print("wrote", D / "player_stats.png"); print(open(D / "player_stats.csv").read())
