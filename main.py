"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from the input directory (the MAKEFUN_INPUT_DIR
environment variable, or /input) and writes a ranked list of at most 10
eligible game ids (visits under 25,000) to the output directory
(MAKEFUN_OUTPUT_DIR, or /output): one <id>.out per <id>.in.

Method: a logistic-regression forecaster fitted on the 12 public practice
snapshots.  Each game is scored from its growth trend (log-linear slopes of
its daily visits), its recent level against the visits it still needs to
reach 100,000, its favorites share and session length, and its age.  The
week's platform drift (median growth slope of the established games) gates
the answer: in a week drifting hard down, no game is picked at all, and the
list length adapts to the week type (viral weeks get 10 picks, quiet weeks
get 3).  Pure Python 3 standard library, fully deterministic.
"""

import glob
import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"

# Logistic regression fitted on the 12 public practice snapshots
# (2325 eligible games, 68 breakouts; L2 lambda 1.0, 400 gradient steps).
# Feature order matches FEATURES below.
MU = [8.060291, 4.727516, 4.624823, 4.445359, 0.014552, 0.015252, 0.011736,
      -0.000699, 2.404158, 1.960683, 0.052467, 0.694935, 0.043391, 3.651685,
      0.256344, 0.109277, 0.085605, 0.091089, 1.268239, -2.261457, 1.137279,
      0.147742, 11.446982, -0.001076]
SD = [1.31499, 1.571009, 1.50224, 1.429476, 0.143073, 0.086941, 0.223216,
      0.108177, 2.641079, 1.904959, 0.029847, 0.387407, 0.042145, 1.480906,
      0.436614, 0.23241, 0.127134, 0.147724, 0.430682, 1.557469, 2.223541,
      0.287697, 0.071477, 0.01875]
W = [0.073299, 0.71887, 0.046549, 0.095253, -0.032298, 0.390444, -0.170497,
     -0.356512, 0.807911, -0.32897, 0.400894, 0.245298, -0.082864, -0.415539,
     -0.244147, 0.020931, -0.327753, 0.101693, -0.245575, 0.225346, 0.031165,
     0.21237, 0.133381, 0.663253, -4.765856]

THRESHOLD = 0.08    # minimum breakout probability to list a game
GATE = -0.018       # platform drift below this: list nothing at all
ELIGIBLE_MAX = 25000
TARGET = 100000


def log_slope(daily):
    """Slope of log daily visits against day index (least squares)."""
    xs = []
    ys = []
    for t, v in enumerate(daily):
        if v > 0:
            xs.append(float(t))
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = sum((x - xm) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def platform_drift(games):
    """Median growth slope of the established games (visits >= 25k)."""
    slopes = [log_slope(g.get("daily_visits") or [])
              for g in games if g.get("visits", 0) >= ELIGIBLE_MAX]
    return median(slopes)


def features(game, drift):
    dv = game.get("daily_visits") or []
    n = len(dv)
    visits = game.get("visits", 0)
    last = dv[-1] if dv else 0
    d7 = sum(dv[-7:]) / 7.0
    d14 = sum(dv) / n if n else 0.0
    srt = sorted(dv)
    med = srt[n // 2] if n else 0
    need = (TARGET - visits) / 30.0
    s7 = log_slope(dv[-7:])
    s14 = log_slope(dv)
    s4 = log_slope(dv[-4:])
    base = sorted(dv[-3:])[1] if n >= 3 else last
    s = max(-0.02, min(0.12, s7))
    proj = visits + sum(base * ((1.0 + s) ** t) for t in range(30))
    prev = sorted(dv[:-1]) if n > 1 else [med]
    prevmed = prev[(len(prev) - 1) // 2] if prev else med
    fav = game.get("favorites", 0) / max(1, visits)
    sess = game.get("avg_session_min", 0.0) or 0.0
    age = game.get("days_since_release", 1) or 1
    return [
        math.log1p(visits),
        math.log1p(last),
        math.log1p(d7),
        math.log1p(d14),
        s7, s14, s4, s7 - s14,
        math.log1p(max(0, last - med)),
        math.log1p(max(dv) / max(1, med)) if dv else 0.0,
        fav,
        sess / 20.0,
        fav * sess / 20.0,
        math.log1p(age),
        1.0 if age < 14 else 0.0,
        last / max(1.0, need),
        d7 / max(1.0, need),
        base / max(1.0, need),
        d7 / max(1.0, d14),
        math.log(max(1.0, proj) / float(TARGET)),
        math.log(max(1.0, last) / max(1.0, prevmed)),
        sum(1 for v in dv if v == 0) / max(1, n),
        math.log(max(1, TARGET - visits)),
        drift,
    ]


def breakout_probability(game, drift):
    feats = features(game, drift)
    z = W[-1]
    for f, mu, sd, w in zip(feats, MU, SD, W):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < GATE:
        return []
    if drift > 0.015:
        maxn = 10
    elif drift > -0.002:
        maxn = 6
    else:
        maxn = 3
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        p = breakout_probability(game, drift)
        if p >= THRESHOLD:
            scored.append((p, game.get("id")))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:maxn]]


def clean_output_dir():
    """Remove stale answer files inside the output dir, never the dir."""
    try:
        for name in os.listdir(OUTPUT_DIR):
            path = os.path.join(OUTPUT_DIR, name)
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
    except OSError:
        pass


def main():
    inputs = sorted(glob.glob(os.path.join(INPUT_DIR, "*.in")))
    if not inputs and len(sys.argv) > 1:
        inputs = [sys.argv[1]]
    clean_output_dir()
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    except OSError:
        pass
    for path in inputs:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(OUTPUT_DIR, stem + ".out")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}))
        except OSError:
            pass


if __name__ == "__main__":
    main()
