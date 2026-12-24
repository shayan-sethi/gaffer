#!/usr/bin/env python3
"""Build a hand-check page: N labelled frames from a pipeline run, with a form for the reviewer.
  python make_gt_check.py <run_dir> <video> <out_dir> [n=20]"""
import sys, json, csv, cv2, numpy as np
from pathlib import Path
run, video, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 20
meta = json.load(open(run / "meta.json")); fps, stride, st = meta["fps"], meta["stride"], meta["start_frame"]
ids = json.load(open(run / "identities.json"))
ball = [(float(r["t"]), float(r["x"]), float(r["y"]), r["source"], float(r["conf"])) for r in csv.DictReader(open(run / "ball_track.csv")) if r["x"] != ""]
cap = cv2.VideoCapture(video); total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
times = np.linspace(3, total - 3, N); out.mkdir(parents=True, exist_ok=True); S = 1600 / 2560; Y0, Y1 = meta["band_y0"], meta["band_y1"]; frames = []
COL = {"Y": (0, 215, 255), "R": (60, 60, 255)}
for k, t in enumerate(times):
    f = int(round(t * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
    if not ok: continue
    row = int(round((f - st) / stride)); labs = []
    for I in ids.values():
        r = I["rows"].get(str(row)) or I["rows"].get(str(row - 1)) or I["rows"].get(str(row + 1))
        if not r: continue
        x0, y0, x1, y1 = r[:4]; c = COL.get(I["team"], (200, 200, 200)); cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), c, 3)
        cv2.putText(im, I["label"], (int(x0), int(y0) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.3, c, 3); labs.append(I["label"])
    b = min(ball, key=lambda q: abs(q[0] - t)); bm = None
    if abs(b[0] - t) < 0.1:
        cv2.circle(im, (int(b[1]), int(b[2])), 28, (0, 255, 0), 3); bm = b[3]
    name = f"f{k + 1:02d}.jpg"; cv2.imwrite(str(out / name), cv2.resize(im[Y0:Y1], (1600, int((Y1 - Y0) * S))), [cv2.IMWRITE_JPEG_QUALITY, 85])
    frames.append(dict(n=k + 1, t=round(t, 1), img=name, labels=sorted(labs), ball=bm))
html = """<!doctype html><meta charset=utf-8><title>Hand check</title><style>
body{font:15px system-ui;max-width:1100px;margin:20px auto;padding:0 12px;background:#fafafa;color:#222}
.f{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px;margin:16px 0}.f img{width:100%;border-radius:4px}
label{margin-right:12px;white-space:nowrap}.row{margin:6px 0}h3{margin:4px 0}.k{color:#666}
textarea{width:100%;height:160px;font:12px monospace}button{font-size:16px;padding:8px 16px}</style>
<h2>Hand check: is the tracking right?</h2>
<p>Each frame has coloured boxes with an ID (Y = yellow team, R = red team) and a <b>green circle</b> where the ball is marked. Boxes mark players; the same ID should stay on the same person across frames.
Tick <b>Wrong</b> only for a box whose ID is clearly on the wrong person, or a box that isn't on a player. Zoom in (click image) if the ball is tiny. If unsure, leave it unticked.</p>
<div id=app></div><h3>When finished</h3><p><button onclick=done()>Make my answers</button> then copy the text below and paste it into the chat.</p><textarea id=out readonly></textarea>
<script>const F=__DATA__;const app=document.getElementById('app');
F.forEach(f=>{const d=document.createElement('div');d.className='f';d.innerHTML=`<h3>Frame ${f.n} <span class=k>at ${f.t}s</span></h3><a href="${f.img}" target=_blank><img src="${f.img}"></a>
<div class=row><b>Player boxes</b> (tick if WRONG): ${f.labels.map(l=>`<label><input type=checkbox data-f=${f.n} data-l=${l}> ${l}</label>`).join('')||'<i>no boxes</i>'}</div>
<div class=row><label><input type=checkbox id=m${f.n}> A player is visible with NO box</label></div>
<div class=row><b>Ball</b> (${f.ball?'green circle drawn':'nothing drawn'}): ${(f.ball?[['ok','circle is on the ball'],['bad','circle is NOT on the ball'],['hid','ball not visible to me']]:[['miss','ball is visible but not marked'],['hid','ball not visible to me']]).map(([v,t])=>`<label><input type=radio name=b${f.n} value=${v}> ${t}</label>`).join('')}</div>`;app.appendChild(d)});
function done(){const R=F.map(f=>({frame:f.n,t:f.t,wrong_ids:[...document.querySelectorAll(`input[data-f="${f.n}"]:checked`)].map(e=>e.dataset.l),missing_player:document.getElementById('m'+f.n).checked,ball:(document.querySelector(`input[name=b${f.n}]:checked`)||{}).value||'unanswered',marked:f.ball,n_boxes:f.labels.length}));
document.getElementById('out').value=JSON.stringify(R);}</script>""".replace("__DATA__", json.dumps(frames))
(out / "index.html").write_text(html, encoding="utf-8"); json.dump(frames, open(out / "frames.json", "w")); print(len(frames), "frames ->", out / "index.html")
