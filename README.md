# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Wanxt27/u-janzen-roblox-radar-bot/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Wanxt27/u-janzen-roblox-radar-bot/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A logistic-regression ranker for the make.fun bounty
**"Undervisited Radar: Rank the Next Roblox Breakout"** ($500, top 15).

## Method

Each snapshot game is scored with a logistic model over 14 features of its
recent daily visits, favorites share, session length and age: recent volume
(log of the last-3-day mean), 7- and 14-day log-slopes, growth ratio, the
favorites/visits ratio, average session length, log age and an over-60-days
flag, a one-day spike ratio, log total visits, the count of non-zero days,
the last day over the last-7-day mean, log of the last-3-day mean over the
daily visits still needed to reach 100,000, and the share of recent days
above the first-week mean. The fitted weights are baked into `main.ts`.

A platform-drift gate guards the weak weeks: when the whole snapshot's
last-3-days total is less than 1.08× its first-3-days total, the answer is
an empty list — the correct answer for a week where nothing breaks out.

Eligible games (under 25,000 visits) with a breakout probability of at
least 0.25 are ranked strongest first, at most 10.

## Usage

```sh
node main.ts                 # reads /input/<id>.in, writes /output/<id>.out
node main.ts <in> <out>      # explicit paths
```

Node 22, standard library only, deterministic, no network, no randomness.
