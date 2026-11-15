#!/usr/bin/env python3
"""
Ball path + passes on a 2D plan view (same coordinates as player_stats.py: x = left goal 0 -> right goal 1, depth = far line 0 -> frame bottom 1).
  python ball_map.py <run_dir> <rows_per_second> "<goal rects>"      writes <run_dir>/ball_map.png and pass_network.csv
Ball path: only clearly seen positions, broken at every gap (nothing is drawn where the ball was not seen).
Passes: arrows from the passer's position to the receiver's position at the time of the pass; goals / shots as markers.
"""
import sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); RPS = float(sys.argv[2]); GOALS = [[float(v) for v in g.split(",")] for g in sys.argv[3].split(";")] if len(sys.argv) > 3 else []
meta = json.load(open(D / "meta.json")); ids = json.load(open(D / "identities.json")); H = int(meta["height"]); Y0F = 666.0
GX = sorted([(g[0] + g[2]) / 2 for g in GOALS]) if len(GOALS) >= 2 else [0.0, float(meta["width"])]
gx0, gx1 = GX[0], GX[-1]
nx = lambda x: (x - gx0) / (gx1 - gx0); ny = lambda y: (y - Y0F) / (H - Y0F)
ev = json.load(open(D / "pass_events.json")); shots = json.load(open(D / "shot_events.json")) if (D / "shot_events.json").exists() else []
byl = {I["label"]: {int(r): b for r, b in I["rows"].items()} for I in ids.values()}


def feet(label, row):
    d = byl.get(label, {})
    for q in (row, row - 1, row + 1, row - 2, row + 2):
        if q in d:
            b = d[q]; return nx((b[0] + b[2]) / 2), ny(b[3])
    return None


runs, cur = [], []                                                   # visible ball runs (det / short interp only), broken at gaps
last_t = None
for r in csv.DictReader(open(D / "ball_track.csv")):
    if r["x"] != "" and r["source"] in ("det", "interp"):
        t = float(r["t"]); p = (t, nx(float(r["x"])), ny(float(r["y"])))
        if cur and (t - cur[-1][0] > 0.3 or np.hypot(p[1] - cur[-1][1], p[2] - cur[-1][2]) > 0.08):
            runs.append(cur); cur = []
        cur.append(p)
if cur:
    runs.append(cur)
seen_s = sum(len(r) for r in runs) * 0.08

TC = {"R": "#e8452c", "Y": "#b5b410", "T": "#4a90d9"}
team = {I["label"]: I["team"] for I in ids.values()}
fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1.6, 1])
ax = fig.add_subplot(gs[:, 0]); ax.set_title("Ball path and passes (left goal to right goal; top = far side). Ball drawn only where it was clearly seen.")
cm = plt.get_cmap("viridis"); tmax = max(r[-1][0] for r in runs) if runs else 1
for run in runs:
    if len(run) < 2:
        continue
    pts = np.array([[p[1], p[2]] for p in run]); ts = np.array([p[0] for p in run])
    for a, b, tt in zip(pts, pts[1:], ts):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=cm(tt / tmax), lw=2.2, alpha=0.9)
for r in ev:
    a, b = feet(r["frm"], r["frm_row"]), feet(r["to"], r["row"])
    if a and b:
        col = "#2a9d3a" if r["kind"] == "pass" else "#c1121f"
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=col, lw=2, ls="-" if r["confidence"] == "seen" else "--", shrinkA=4, shrinkB=4))
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.012, f"{r['kind']} {r['frm']}>{r['to']} {r['t']:.0f}s", fontsize=7, color=col, ha="center")
for s in shots:
    j = min((p for run in runs for p in run), key=lambda p: abs(p[0] - s["t"]), default=None)
    if j:
        ax.scatter([j[1]], [j[2]], marker="*", s=420, color="gold", edgecolor="k", zorder=5); ax.text(j[1], j[2] - 0.03, f"{s['kind'].upper()} {s['shooter']} {s['t']:.0f}s", fontsize=8, weight="bold", ha="center")
for k, I in ids.items():
    rows = sorted(byl[I["label"]])
    if rows:
        f = feet(I["label"], rows[len(rows) // 2])
        if f:
            ax.scatter([f[0]], [f[1]], s=40, color=TC.get(I["team"], "gray"), zorder=3); ax.text(f[0], f[1] + 0.02, I["label"], fontsize=7, color=TC.get(I["team"], "k"))
ax.axvline(0, color="k", lw=1); ax.axvline(1, color="k", lw=1); ax.set_xlim(-0.1, 1.1); ax.set_ylim(0.6, -0.02)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, tmax)); fig.colorbar(sm, ax=ax, label="time in clip (s)", fraction=0.025, pad=0.01)
ax.text(0.01, 0.58, "solid arrow = pass seen   dashed = probable   red = turnover   dots = player positions at mid-clip", fontsize=8)

axn = fig.add_subplot(gs[0, 1]); labels = sorted(byl, key=lambda l: (team.get(l, ""), l)); n = len(labels)
M = np.zeros((n, n))
for r in ev:
    if r["frm"] in labels and r["to"] in labels:
        M[labels.index(r["frm"]), labels.index(r["to"])] += 1
axn.imshow(M, cmap="Greens", vmin=0, vmax=max(1, M.max())); axn.set_xticks(range(n)); axn.set_xticklabels(labels, rotation=90, fontsize=7); axn.set_yticks(range(n)); axn.set_yticklabels(labels, fontsize=7)
axn.set_title("Who passed to whom (rows = passer, columns = receiver)", fontsize=9)
for i in range(n):
    for j in range(n):
        if M[i, j]:
            axn.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8)
axt = fig.add_subplot(gs[1, 1]); axt.axis("off")
cnt = lambda k, tm: sum(1 for r in ev if r["kind"] == k and team.get(r["frm"]) == tm)
txt = [f"Ball clearly seen for about {seen_s:.0f} s of {max(r['row'] for r in ev) / RPS if ev else 0:.0f}+ s of play", "", "Events (strict mode: ball seen at both ends):"]
txt += [f"  {r['t']:5.1f}s  {r['kind']:<8} {r['frm']} -> {r['to']}   ({r['confidence']})" for r in ev] or ["  none"]
txt += [""] + [f"  {s['t']:5.1f}s  {s['kind'].upper()} by {s['shooter']}" for s in shots]
txt += ["", "Pass counts are minimums: passes where the ball was hidden are not counted."]
axt.text(0, 1, "\n".join(txt), va="top", fontsize=8, family="monospace")
fig.savefig(D / "ball_map.png", dpi=110, bbox_inches="tight")
with open(D / "pass_network.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["passer", "receiver", "count"])
    for i in range(n):
        for j in range(n):
            if M[i, j]:
                w.writerow([labels[i], labels[j], int(M[i, j])])
print("wrote", D / "ball_map.png")
