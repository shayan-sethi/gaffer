#!/usr/bin/env python3
"""
Shots and goals from the ball track + player spells (fixed camera). Rule based, tick/seconds based like pass_events.py.
  python shot_events.py <run_dir> <sfps> "x1,y1,x2,y2;x1,y1,x2,y2"      goal mouths in full-frame pixels (fixed camera: marked once per camera, like the pitch mask)
  (or env GOALS)  writes <run_dir>/shot_events.json and shot_events.txt
A shot  = the ball moves fast and straight at a goal mouth after a player's touch (path reaches the mouth within a tolerance).
A goal  = the ball is inside the mouth (hidden-in-the-net gaps count) for at least DWELL_S seconds.
Other shots: 'on target, stopped' (in the mouth, left again quickly = saved / blocked), 'wide' (passed the mouth without entering).
"""
import sys, os, csv, json, math
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]); SFPS = float(sys.argv[2]); GOALS = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("GOALS", "")
goals = [[float(v) for v in g.split(",")] for g in GOALS.split(";") if g.strip()]
if not goals:
    sys.exit("no goal rectangles given")
MARGIN = 30.0; DWELL_S = 0.6; MIN_SPEED = 3.0; MAX_SPEED = 14.0   # body-heights per second toward the goal
LOOKBACK_S = 0.7; HIDE_S = 3.0

ids = json.load(open(D / "identities.json"))
hs = [b[3] - b[1] for I in ids.values() for b in I["rows"].values()]
BH = float(np.median(hs))                      # body height in px (scale for speeds / distances)
raw = [(float(r["t"]), r["x"], r["y"], r["source"]) for r in csv.DictReader(open(D / "ball_track.csv"))]
pts = [(t, float(x), float(y)) for t, x, y, s in raw if x != "" and s in ("det", "interp")]
T = np.array([p[0] for p in pts]); X = np.array([p[1] for p in pts]); Y = np.array([p[2] for p in pts])
spells = json.load(open(D / "pass_spells.json")) if (D / "pass_spells.json").exists() else []
rowt = lambda r: r / SFPS
ev = []

def inside(x, y, g, m=MARGIN):
    return g[0] - m <= x <= g[2] + m and g[1] - m <= y <= g[3] + m

for gi, g in enumerate(goals):
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2; gw = g[2] - g[0]
    ins = np.array([inside(x, y, g) for x, y in zip(X, Y)])
    k = 0
    while k < len(pts):
        if not ins[k]:
            k += 1; continue
        k0 = k
        while k + 1 < len(pts) and ins[k + 1] and T[k + 1] - T[k] < 1.5:
            k += 1
        k1 = k; k += 1
        te = T[k0]
        # approach: ball positions in the LOOKBACK window before entering
        w = [i for i in range(k0) if te - LOOKBACK_S <= T[i] < te]
        probable = False
        if len(w) < 2:
            # the ball was HIDDEN on its way to the goal: use the last time it was seen (up to HIDE_S before), if it was already heading at the goal
            prev = [i for i in range(k0) if te - HIDE_S <= T[i] < te]
            if len(prev) < 3:
                continue
            a, b = prev[-3], prev[-1]; dt_ = max(T[b] - T[a], 1e-3); v = np.array([X[b] - X[a], Y[b] - Y[a]]) / dt_; spd = float(np.hypot(*v)) / BH
            to_goal = np.array([cx - X[b], cy - Y[b]]); dist_ = float(np.hypot(*to_goal))
            if spd < 1.2 or dist_ < 1.0 * BH or float(v @ to_goal) / (np.hypot(*v) * dist_ + 1e-9) < 0.8:
                continue                                                                  # not moving at the goal when last seen
            if dist_ / max(te - T[b], 1e-3) / BH < 0.6:
                continue                                                                  # the hidden stretch was too slow for that distance
            w = [b]; probable = True
        d1 = math.hypot(X[k0] - cx, Y[k0] - cy); best = None
        for i in w:                                              # fastest closing speed towards the mouth over any stretch of the lookback window
            d0 = math.hypot(X[i] - cx, Y[i] - cy); sp_ = (d0 - d1) / max(1e-3, te - T[i]) / BH
            if d0 - d1 >= 1.0 * BH and (best is None or sp_ > best[0]):
                best = (sp_, i)
        if probable and best is not None and best[0] <= MAX_SPEED:
            pass
        elif best is None or best[0] < MIN_SPEED or best[0] > MAX_SPEED:          # faster than any kick = the ball track jumped, not a shot
            continue
        speed, i0 = best
        # leave time: first confident point outside the mouth after the run; the ball may be hidden in the net in between
        nxt = next((i for i in range(k1 + 1, len(pts)) if not ins[i]), None)
        t_leave = T[nxt] if nxt is not None else T[-1] + 9
        dwell = t_leave - T[k1] + (T[k1] - te)
        # shooter: the last spell that ended before the ball got there
        sp = [s for s in spells if rowt(s["last"]) <= te + 0.3]
        shooter = max(sp, key=lambda s: s["last"]) if sp else None
        kind = ("probable goal" if probable else "goal") if dwell >= DWELL_S else ("probable shot on target" if probable else "shot on target, stopped (saved / blocked)")
        ev.append(dict(t=round(float(te), 2), kind=kind, goal=gi, shooter=shooter["label"] if shooter else "?", team=shooter["team"] if shooter else "?",
                       speed_bh_per_s=round(float(speed), 1), dwell_s=round(float(dwell), 2), kick_from=[round(float(X[i0])), round(float(Y[i0]))]))
# ---- shots that did NOT reach the goal (wide, over, saved short, blocked, or cut off by the end of the clip): a fast ball
# KICKED straight at a goal mouth, sustained for a real stretch - not a dribble or a casual pass that briefly points that way.
# (A loose version of this rule, 32 deg / 3.5 bh/s / 0.15 s min, was flagging ordinary dribbling that just happened to face the
# goal's general direction for a moment - confirmed by watching the frames: the shooter was dribbling away from goal, not at it.)
SHOT_SPEED = 6.0; ANGLE = 15.0; MAXD = 9.0; MIND = 1.5; MIN_GRP_S = 0.5; MIN_NET_TOWARD = 2.5
for gi, g in enumerate(goals):
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    flag = []
    for i in range(len(pts)):
        j = int(np.searchsorted(T, T[i] + 0.4))
        if j >= len(pts) or T[j] - T[i] > 0.55 or j - i < 2:
            continue
        v = np.array([X[j] - X[i], Y[j] - Y[i]]) / (T[j] - T[i]); sp = float(np.hypot(*v)) / BH
        to_g = np.array([cx - X[i], cy - Y[i]]); dg = float(np.hypot(*to_g)) / BH
        if sp < SHOT_SPEED or sp > MAX_SPEED or not (MIND <= dg <= MAXD):
            continue
        cosang = float(v @ to_g) / (np.hypot(*v) * np.hypot(*to_g) + 1e-9)
        if cosang >= math.cos(math.radians(ANGLE)):
            flag.append((T[i], sp, dg, i))
    # group flagged moments (within 0.5 s of each other) into one attempt; it must be sustained, not a one-frame fluke,
    # and the ball must have actually closed real distance on the goal over the whole stretch (a kick, not noise)
    k_ = 0
    while k_ < len(flag):
        m_ = k_
        while m_ + 1 < len(flag) and flag[m_ + 1][0] - flag[m_][0] < 0.5:
            m_ += 1
        grp = flag[k_:m_ + 1]; k_ = m_ + 1
        if grp[-1][0] - grp[0][0] < MIN_GRP_S:
            continue
        if grp[0][2] - grp[-1][2] < MIN_NET_TOWARD:               # net approach (start dist - end dist) too small over the whole stretch
            continue
        t0 = float(grp[0][0])
        if any(abs(e["t"] - t0) < 2.0 and e.get("goal") == gi for e in ev):
            continue                                           # already reported as a shot that reached the goal
        # shooter must have just touched the ball (a spell ending close to t0), not some stale earlier possession
        sp = [q for q in spells if t0 - 0.4 <= rowt(q["last"]) <= t0 + 0.2]; shooter = max(sp, key=lambda q: q["last"]) if sp else None
        i1 = grp[-1][3]; end_d = grp[-1][2]
        ev.append(dict(t=round(t0, 2), kind="shot off target / not on goal" if end_d > 1.0 else "shot (cut off before the goal)", goal=gi, shooter=shooter["label"] if shooter else "?",
                       team=shooter["team"] if shooter else "?", speed_bh_per_s=round(float(max(q[1] for q in grp)), 1), dwell_s=0.0, kick_from=[round(float(X[grp[0][3]])), round(float(Y[grp[0][3]]))]))

# ---- GOALMOUTH SCRAMBLE: the ball itself is often invisible here (buried under players), so don't wait for a ball-track signal at
# all - use what we DO fully trust, the player positions. Several players from BOTH teams packed tight around one goal, sustained,
# is itself the event (a shot, a block, a goal-line scramble) even when the ball was never seen entering or leaving it.
CROWD_R = 1.1; CROWD_MIN_S = 0.6; CROWD_MIN_EACH = 2
rows_ = sorted({int(r) for I in ids.values() for r in I["rows"]})
for gi, g in enumerate(goals):
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    near_by_row = {}
    for row in rows_:
        near = []
        for I in ids.values():
            b = I["rows"].get(str(row))
            if not b:
                continue
            fx, fy = (b[0] + b[2]) / 2, b[3]
            if math.hypot(fx - cx, fy - cy) <= CROWD_R * BH:
                near.append(I)
        by_team = {}
        for I in near:
            by_team.setdefault(I.get("team", "?"), 0); by_team[I.get("team", "?")] += 1
        crowded = len(near) >= 3 and sum(1 for v in by_team.values() if v >= 1) >= 2 and max(by_team.values(), default=0) < len(near)
        near_by_row[row] = (crowded, rowt(row))
    crows = [row for row in rows_ if near_by_row[row][0]]                 # crowded rows only; group with a gap tolerance so one
    k_ = 0                                                                 # missed/occluded row in the middle doesn't split one scramble into two
    while k_ < len(crows):
        k0 = k_
        while k_ + 1 < len(crows) and crows[k_ + 1] - crows[k_] <= 4:
            k_ += 1
        t0, t1 = near_by_row[crows[k0]][1], near_by_row[crows[k_]][1]; k_ += 1
        if t1 - t0 < CROWD_MIN_S:
            continue
        if any(abs(e["t"] - t0) < 2.5 and e.get("goal") == gi for e in ev):
            continue                                           # already reported some other way (a clean shot/goal)
        sp = [q for q in spells if t0 - 1.5 <= rowt(q["last"]) <= t0 + 0.3]; shooter = max(sp, key=lambda q: q["last"]) if sp else None
        ev.append(dict(t=round(t0, 2), kind="goalmouth scramble (ball not clearly seen - possible shot/block/goal-line chance)", goal=gi,
                       shooter=shooter["label"] if shooter else "?", team=shooter["team"] if shooter else "?", speed_bh_per_s=None, dwell_s=round(t1 - t0, 2), kick_from=None))

# ---- LONG-RANGE EFFORT feeding a scramble: a hard kick from distance often goes dark in the ball track at the exact instant of the
# kick (flight loss - see the occlusion-training notes), so the spell-based shooter above can miss a strike that happened well before
# the scramble, with nobody credited near the ball in between. Walk back from each scramble to where the ball was last actually
# seen, and check who was standing right next to it there - a different, earlier player than the scramble's own shooter.
raw_rows = sorted(raw, key=lambda r: r[0])
GAP_THRESH_S = 0.3; LOOKBACK_MAX_S = 5.0
for e in [e for e in ev if e["kind"].startswith("goalmouth scramble")]:
    t0 = e["t"]
    before = [r for r in raw_rows if t0 - LOOKBACK_MAX_S <= r[0] < t0]
    # walk backward through the ball track: step past any continuously-visible stretch feeding into the scramble, and stop at
    # the first REAL hidden gap (>= GAP_THRESH_S) behind it - the ball position right before that gap is where the flight began
    last = None; run_gap = 0.0; prev_t = t0
    for r in reversed(before):
        if r[2] == "":
            run_gap += prev_t - r[0]
        else:
            if run_gap >= GAP_THRESH_S:
                last = r; break
            run_gap = 0.0
        prev_t = r[0]
    if last is None:
        continue                                                        # the ball was visible all the way back - nothing hidden to explain
    gx, gy = float(last[1]), float(last[2])
    best = None
    for I in ids.values():
        row_t = round(last[0] * SFPS)
        b = I["rows"].get(str(row_t)) or I["rows"].get(str(row_t - 1)) or I["rows"].get(str(row_t + 1))
        if not b:
            continue
        fx, fy = (b[0] + b[2]) / 2, b[3]
        d = math.hypot(fx - gx, fy - gy)
        if d <= 1.0 * BH and (best is None or d < best[0]):
            best = (d, I)
    if best is None or best[1].get("label") == e["shooter"] or t0 - last[0] < 0.8:
        continue                                                        # no one close enough, or it's the same player, or too close in time to be a separate effort
    ev.append(dict(t=round(float(last[0]), 2), kind=f"long-range effort toward goal {e['goal']} (ball lost in flight - not confirmed)",
                   goal=e["goal"], shooter=best[1].get("label", "?"), team=best[1].get("team", "?"), speed_bh_per_s=None,
                   dwell_s=round(t0 - last[0], 2), kick_from=[round(gx), round(gy)]))
ev.sort(key=lambda e: e["t"])
lines = [f"{len(ev)} shot(s) at the goals ({sum(e['kind'] in ('goal', 'probable goal') for e in ev)} goals); body height {BH:.0f} px"]
for e in ev:
    if e["speed_bh_per_s"] is None and e["kind"].startswith("long-range"):
        lines.append(f"  {e['t']:5.1f}s  {e['kind']:<42} by {e['shooter']}  (ball dark for {e['dwell_s']} s right after this)")
    elif e["speed_bh_per_s"] is None:
        lines.append(f"  {e['t']:5.1f}s  {e['kind']:<42} by {e['shooter']}  (crowd at the goal for {e['dwell_s']} s)")
    else:
        lines.append(f"  {e['t']:5.1f}s  {e['kind']:<42} by {e['shooter']}  (closing speed {e['speed_bh_per_s']} body-heights/s, in the goal {e['dwell_s']} s)")
json.dump(ev, open(D / "shot_events.json", "w"), indent=1); open(D / "shot_events.txt", "w").write("\n".join(lines)); print("\n".join(lines))
