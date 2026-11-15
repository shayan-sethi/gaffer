#!/usr/bin/env python3
"""Is the camera fixed for a window?  Compares the static background (banner / fence strip) at several moments of the window with phase correlation.
  python camera_steady.py <video> <start_s> <seconds>      prints the largest background shift in px (a fixed camera: < ~4 px) and exit code 0 if steady, 1 if not."""
import sys, cv2, numpy as np
v, s, sec = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
cap = cv2.VideoCapture(v); fps = cap.get(cv2.CAP_PROP_FPS); W = int(cap.get(3))
def strip(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, im = cap.read()
    if not ok:
        return None
    g = cv2.cvtColor(im[300:620, :], cv2.COLOR_BGR2GRAY).astype(np.float32); return cv2.GaussianBlur(g, (5, 5), 0)
ref = strip(s); worst = 0.0
for t in np.linspace(s + 1, s + sec, 8):
    cur = strip(t)
    if cur is None or ref is None:
        worst = 999; break
    (dx, dy), resp = cv2.phaseCorrelate(ref, cur); worst = max(worst, float(np.hypot(dx, dy)), 0 if resp > 0.1 else 999)
print(f"{worst:.1f}"); sys.exit(0 if worst < 6 else 1)
