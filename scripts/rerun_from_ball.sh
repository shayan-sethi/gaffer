#!/usr/bin/env bash
# Re-run only the ball stages and everything after them on an existing run (players are kept): ball detection (with the ball-vs-boot verifier) -> ball track -> teams -> passes -> video.
# usage: bash scripts/rerun_from_ball.sh <run_dir> <band_y0> <band_y1>      env: BALL_STEP, STEP_S, BALL_WEIGHTS, PY
set -e
cd "$(dirname "$0")/.."
if [ -n "$PY" ]; then :; elif [ -x .local_data/venv_gpu/Scripts/python.exe ]; then PY=.local_data/venv_gpu/Scripts/python.exe; else PY=python3; fi
D=$1; Y0=$2; Y1=$3; BALL_STEP=${BALL_STEP:-1}; STEP_S=${STEP_S:-0.04}
BALL_WEIGHTS=${BALL_WEIGHTS:-.local_data/ball_scale_model/run/weights/best.pt}
SF=$($PY -c "import json;m=json.load(open('$D/meta.json'));print(m['fps']/m['stride'])"); N=$(wc -l < $D/dets.jsonl | tr -d ' ')
mv -f $D/ball_hi.jsonl $D/ball_hi_before_verifier.jsonl 2>/dev/null || true
echo "ball detection"; BALL_WEIGHTS=$BALL_WEIGHTS TILE_W=1280 $PY scripts/ball_tiles_hi.py $D $BALL_STEP $Y0 $Y1 0.08 2>&1 | grep -E "verifier|done|Traceback|Error"
echo "ball track"; BK_HI=1 BK_STEP_S=$STEP_S $PY scripts/ball_kalman.py track $D $SF 2>&1 | tail -2
echo "passes"; $PY scripts/pass_events.py $D $SF 0 | tee $D/pass_events.txt
echo "video"; $PY scripts/render_sam2.py $D $N $D/passes_teams.webm 2>&1 | grep -E "wrote|Traceback|Error"
