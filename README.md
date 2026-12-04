# Undervisited Radar: Rank the Next Roblox Breakout

make.fun entry for the **"Undervisited Radar: Rank the Next Roblox Breakout"**
bounty — $500 total prize, closes 6 Dec 2026 20:00 UTC.

- Bounty: https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
- Program: `main.py` (Python 3.13, standard library only)

## What it does

Reads one snapshot JSON from `/input/<id>.in` — Roblox game records with
total visits, favorites, average session length, days since release, and the
last 14 days of daily visits — and writes a ranked list of at most 10
eligible game ids (visits under 25,000) to `/output/<id>.out`: the games most
likely to pass 100,000 visits within the next 30 days, likeliest first.

## Method

A logistic-regression forecaster fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts). Each game is scored from:

- growth trend — log-linear slopes of daily visits over the last 4, 7, and
  14 days, plus acceleration and a 30-day exponential projection;
- recent level against the visits it still needs to reach 100,000;
- staying power — favorites share and average session length;
- age (new launches vs. established games) and spike detection.

The week's platform drift (median growth slope of the established games)
gates the answer: in a week drifting hard down, the program lists nothing
(the no-breakout weeks), and the list length adapts to the week type —
10 picks in viral weeks, 6 in normal weeks, 3 in quiet weeks.

## Practice results (official checker, bar 0.4)

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.000 pass | p07 | 0.565 pass |
| p01  | 0.000 fail | p08 | 0.936 pass |
| p02  | 0.469 pass | p09 | 0.687 pass |
| p03  | 0.469 pass | p10 | 1.000 pass |
| p04  | 0.321 fail | p11 | 1.000 pass |
| p05  | 0.433 pass | p12 | 1.000 pass |
| p06  | 0.519 pass | | |

10 of 12 practice snapshots pass (total score 7.40/12); leave-one-snapshot-out
validation of the same configuration scores 7.27/12 with 10/12 passing.
The two misses are quiet weeks where one breakout each was unpredictable
from the snapshot (flat games that only started rising afterwards).

## Rehearsal

Run as uid 65534 with no network, repository read-only, separate output
directory: exit 0, byte-identical outputs across two runs, ~0.05 s per case
(cap 2 s).
