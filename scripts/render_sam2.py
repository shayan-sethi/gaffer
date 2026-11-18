#!/usr/bin/env python3
"""Render a clip from identities.json (SAM 2 identities), ball_track.csv and pass_events.json: boxes coloured by team, labels, ball ring + trail, pass captions, running tally.
python render_sam2.py <out_dir> <n_rows> [outfile]"""
import math, sys, json, csv
from pathlib import Path
import numpy as np, cv2

D = Path(sys.argv[1]); N = int(sys.argv[2]); OUTF = Path(sys.argv[3]) if len(sys.argv) > 3 else D / "sam2_render.webm"
meta = json.load(open(D / "meta.json")); ids = json.load(open(D / "identities.json")); ev = json.load(open(D / "pass_events.json")); HAS_SHOTS = (D / "shot_events.json").exists(); shots = json.load(open(D / "shot_events.json")) if HAS_SHOTS else []
ev = [e for e in ev if not any(g["kind"] == "goal" and g["t"] - 0.3 <= e["t"] <= g["t"] + 3.5 for g in shots)]   # the ball being fetched out of the net after a goal is not a pass / turnover
Y0 = int(meta.get("band_y0", 0)); Y1 = int(meta.get("band_y1", meta["height"])); W = meta["width"]; S = 0.5; sfps = meta["fps"] / meta["stride"]
ball = []
for r in csv.DictReader(open(D / "ball_track.csv")):
    if r["x"] != "" and r["source"] in ("det", "interp"):
        ball.append((float(r["t"]), float(r["x"]), float(r["y"])))
bt = np.array([b[0] for b in ball]) if ball else np.zeros(0)
COL = {"W": (168, 95, 255), "B": (255, 168, 74), "R": (0, 120, 255), "Y": (60, 235, 205), "T": (255, 200, 80)}
PAL = [(255,120,120),(120,255,120),(120,120,255),(255,255,120),(255,120,255),(120,255,255),(0,160,255),(160,0,255),(255,160,0),(0,255,160),(200,200,200),(90,90,255),(60,200,60),(200,60,200)]
PC = {I["label"]: PAL[i % len(PAL)] for i, I in enumerate(ids.values())}
colof = lambda I: COL[I["team"]] if I["team"] in COL else PC[I["label"]]
cap = cv2.VideoCapture(meta["video"]); cap.set(cv2.CAP_PROP_POS_FRAMES, meta["start_frame"])
sys.path.insert(0, str(Path(__file__).resolve().parent)); import device
vw, OUTF = device.video_writer(OUTF, sfps, (int(W * S), int((Y1 - Y0) * S)))
inf = []
if (D / "ball_infer.csv").exists():                                  # hidden-ball inference: where the ball probably is while nobody can see it
    inf = [(float(q["t"]), int(q["seen"]), float(q["mean_x"]), float(q["map_x"] if "map_x" in q else q["x"]), float(q["y"]), float(q["spread_px"]), float(q["p_out"])) for q in csv.DictReader(open(D / "ball_infer.csv"))]
it = np.array([q[0] for q in inf]) if inf else np.zeros(0)
trail = []
for r in range(N):
    ok, im = cap.read()
    if not ok:
        break
    for _ in range(meta["stride"] - 1):
        cap.grab()
    im = im[Y0:Y1].copy(); t = r / sfps
    for I in ids.values():
        b = I["rows"].get(str(r))
        if b:
            c = colof(I)
            cv2.rectangle(im, (int(b[0]), int(b[1] - Y0)), (int(b[2]), int(b[3] - Y0)), c, 2)
            cv2.putText(im, I["label"], (int(b[0]), int(b[1] - Y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    j = int(np.argmin(np.abs(bt - t))) if len(bt) else None
    if j is not None and abs(bt[j] - t) <= 0.1:
        trail.append((int(ball[j][1]), int(ball[j][2] - Y0)))
    else:
        trail.append(None)
    seg = []                                                       # the trail is only the CONTIGUOUS run of visible ball positions ending now; it breaks at every gap and never jumps
    for p_ in reversed(trail[-10:]):
        if p_ is None or (seg and math.hypot(p_[0] - seg[-1][0], p_[1] - seg[-1][1]) > 120):
            break
        seg.append(p_)
    for a, b2 in zip(seg[::-1], seg[::-1][1:]):
        cv2.line(im, a, b2, (255, 255, 255), 1)
    if trail[-1]:
        cv2.circle(im, trail[-1], 12, (255, 255, 255), 2)
    elif len(it):                                                  # ball not seen: dashed circle where it most likely is, sized by how unsure the filter is (nothing if it is probably out of the picture)
        q = inf[int(np.argmin(np.abs(it - t)))]
        if q[6] < 0.5 and q[5] < 260:
            cx, cy = int(q[3]), int(q[4] - Y0); rad = int(max(18, min(q[5], 160)))
            for a0 in range(0, 360, 30):
                cv2.ellipse(im, (cx, cy), (rad, rad), 0, a0, a0 + 15, (0, 215, 255), 2)
            cv2.putText(im, "ball?", (cx + rad + 4, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
    shown = [e for e in ev if 0 <= t - e["t"] <= 2.0][-3:]
    for n, e in enumerate(shown):
        txt = f"{e['kind'].upper()}{'?' if e['confidence'] != 'seen' else ''}  {e['frm']} -> {e['to']}"
        cv2.putText(im, txt, (14, 60 + 34 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5); cv2.putText(im, txt, (14, 60 + 34 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for e in [e for e in shots if -0.4 <= t - e["t"] <= 3.0]:         # shot / goal banner (the kick is a few tenths of a second before the ball reaches the goal)
        goal = e["kind"] in ("goal", "probable goal"); txt = (f"GOAL!  {e['shooter']}" if goal else (f"SHOT ON TARGET  {e['shooter']}" if "on target" in e["kind"] else f"SHOT  {e['shooter']}  (off target)"))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4); x0 = int((im.shape[1] - tw) / 2); y0_ = im.shape[0] - 60
        cv2.putText(im, txt, (x0, y0_), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 9); cv2.putText(im, txt, (x0, y0_), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 215, 255) if goal else (255, 255, 255), 4)
    done = [e for e in ev if e["t"] <= t]
    shots_done = [e for e in shots if e["t"] <= t]
    tally = f"t={t:4.1f}s   passes so far: {sum(e['kind'] == 'pass' for e in done)}" + (f"   turnovers {sum(e['kind'] in ('turnover', 'interception') for e in done)} ({sum(e['kind'] == 'interception' for e in done)} intercepted)" if any(I['team'] in COL for I in ids.values()) else "") + (f"   shots {len(shots_done)}  goals {sum(e['kind'] in ('goal', 'probable goal') for e in shots_done)}" if HAS_SHOTS else "")
    cv2.putText(im, tally, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5); cv2.putText(im, tally, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    vw.write(cv2.resize(im, (int(W * S), int((Y1 - Y0) * S))))
vw.release(); print("wrote", OUTF)
