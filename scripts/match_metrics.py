#!/usr/bin/env python3
"""All metrics for a finished run in one place: per player (movement + ball involvement) and per team.  python match_metrics.py <run_dir> <rows_per_second>
Needs player_stats.csv (player_stats.py), pass_events.json, pass_spells.json, shot_events.json, ball_track.csv.  Writes match_metrics.json / match_metrics_players.csv / match_metrics_teams.csv."""
import sys, json, csv
from pathlib import Path
from collections import defaultdict
D = Path(sys.argv[1]); RPS = float(sys.argv[2])
ps = {r["player"]: r for r in csv.DictReader(open(D / "player_stats.csv"))}
ev = json.load(open(D / "pass_events.json")); spells = json.load(open(D / "pass_spells.json")); shots = json.load(open(D / "shot_events.json")) if (D / "shot_events.json").exists() else []
ids = json.load(open(D / "identities.json")); team = {I["label"]: I["team"] for I in ids.values()}
ball = list(csv.DictReader(open(D / "ball_track.csv"))); seen = sum(1 for r in ball if r["x"] != "" and r["source"] in ("det", "interp")); dur = float(ball[-1]["t"]) if ball else 0
P = defaultdict(lambda: defaultdict(float))
for e in ev:
    if e["kind"] == "pass":
        P[e["frm"]]["passes_made"] += 1; P[e["to"]]["passes_received"] += 1
        if e["confidence"] == "seen":
            P[e["frm"]]["passes_seen"] += 1
    else:
        P[e["frm"]]["ball_lost"] += 1; P[e["to"]]["ball_won"] += 1
for s in spells:
    P[s["label"]]["touch_spells"] += 1; P[s["label"]]["time_on_ball_s"] += max(0.08, (s["last"] - s["first"]) / RPS)
for s in shots:
    P[s["shooter"]]["shots"] += 1; P[s["shooter"]]["goals"] += s["kind"] in ("goal", "probable goal")
rows = []
for k, r in ps.items():
    q = P.get(k, {}); rows.append(dict(player=k, team=r["team"], seconds_tracked=r["seconds_tracked"], distance_m=r["distance_m"], avg_speed_ms=r["avg_speed_ms"], top_speed_ms=r["top_speed_ms"], sprints=r["sprints"],
        pct_walking=r["pct_walking"], pct_jogging=r["pct_jogging"], pct_running=r["pct_running"], pct_sprinting=r["pct_sprinting"], mean_x=r["mean_x"], nearest_opponent_m=r["nearest_opponent_m"],
        touch_spells=int(q.get("touch_spells", 0)), time_on_ball_s=round(q.get("time_on_ball_s", 0), 1), passes_made=int(q.get("passes_made", 0)), passes_received=int(q.get("passes_received", 0)),
        ball_lost=int(q.get("ball_lost", 0)), ball_won=int(q.get("ball_won", 0)), shots=int(q.get("shots", 0)), goals=int(q.get("goals", 0))))
rows.sort(key=lambda r: (r["team"], r["player"]))
with open(D / "match_metrics_players.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
teams = {}
tm_time = {t: sum(r["time_on_ball_s"] for r in rows if r["team"] == t) for t in {r["team"] for r in rows}}; tot_t = sum(tm_time.values()) or 1
for t in sorted(tm_time):
    rr = [r for r in rows if r["team"] == t]; f = lambda k: round(sum(float(r[k]) for r in rr), 1)
    teams[t] = dict(players=len(rr), total_distance_m=f("distance_m"), avg_distance_per_player_m=round(f("distance_m") / len(rr), 1), top_speed_ms=max(float(r["top_speed_ms"]) for r in rr),
        passes=int(f("passes_made")), turnovers_lost=int(f("ball_lost")), balls_won=int(f("ball_won")), shots=int(f("shots")), goals=int(f("goals")),
        time_on_ball_s=round(tm_time[t], 1), share_of_clear_possession_pct=round(100 * tm_time[t] / tot_t))
with open(D / "match_metrics_teams.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["team"] + list(next(iter(teams.values())))); w.writeheader()
    for t, v in teams.items():
        w.writerow(dict(team=t, **v))
meta = dict(clip_seconds=round(dur, 1), ball_clearly_seen_pct=round(100 * seen / max(1, len(ball))), passes=sum(e["kind"] == "pass" for e in ev), turnovers=sum(e["kind"] in ("turnover", "interception") for e in ev), shots=len(shots),
            goals=sum(s["kind"] in ("goal", "probable goal") for s in shots))
json.dump(dict(clip=meta, teams=teams, players=rows), open(D / "match_metrics.json", "w"), indent=1)
print(json.dumps(meta)); print(json.dumps(teams, indent=1))
for r in rows:
    print(f"{r['player']:<4} {r['team']}  dist {r['distance_m']:>5}m  avg {r['avg_speed_ms']}m/s top {r['top_speed_ms']}  sprints {r['sprints']}  on-ball {r['time_on_ball_s']}s ({r['touch_spells']} spells)  passes {r['passes_made']}/{r['passes_received']} (made/recv)  lost {r['ball_lost']} won {r['ball_won']}  shots {r['shots']}")
