// Undervisited Radar: Rank the Next Roblox Breakout
//
// Reads one snapshot (one JSON line: {"snapshot_date": ..., "games": [...]})
// and writes {"ranked": [...]} with at most 10 eligible game ids (visits
// < 25000) most likely to reach 100,000 visits within the 30 days after
// the snapshot, strongest first.
//
// Method: a logistic model over 14 features of each game's recent daily
// visits, favorites share, session length and age. A platform-drift gate
// (whole-snapshot last-3-days vs first-3-days totals) outputs an empty
// list on a weak week, which is the correct answer when nothing breaks
// out. Node 22, stdlib only, deterministic, no network, no randomness.
//
// I/O (the grader does NOT use stdin/stdout):
//   input : $MAKEFUN_INPUT_DIR/<id>.in, else /input/<id>.in;
//           argv[2] overrides with a direct input file path.
//   output: $MAKEFUN_OUTPUT_DIR/<id>.out, else /output/<id>.out;
//           argv[3] overrides with a direct output file path.
//   When a directory is used, the first *.in file in it (sorted by name)
//   is read. A missing or unparseable input yields {"ranked":[]}.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { join, basename, dirname } from "node:path";

// ---------------------------------------------------------------------------
// Fitted logistic model. Each row: [coefficient, mean, standard deviation]
// of the feature. z = intercept + sum(coef * (f - mu) / sd);
// p = 1 / (1 + exp(-z)).
// ---------------------------------------------------------------------------
const INTERCEPT = -6.0578;
const WEIGHTS = [
  [0.8206, 4.7122, 1.5461], // log_last3
  [-0.0596, 0.0146, 0.1431], // slope7
  [1.0023, 0.0153, 0.0869], // slope14
  [0.079, 1.0811, 1.9313], // growth_ratio
  [0.3592, 0.0525, 0.0298], // favr
  [0.3529, 13.8987, 7.7481], // sess
  [0.2974, 3.5728, 1.5817], // log_age
  [-1.0148, 0.3733, 0.4837], // age_gt60
  [-1.5117, 2.5279, 4.8664], // spike
  [0.2747, 8.0594, 1.3163], // log_visits
  [0.4895, 11.9316, 4.0278], // nz
  [1.0669, 1.3694, 1.1923], // last_over_last7
  [0.723, -3.3336, 1.579], // log_last3_over_need
  [0.1906, 0.5213, 0.3559], // consistency
];

const PROB_THRESHOLD = 0.25;
const DRIFT_GATE = 1.08;
const MAX_PICKS = 10;
const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
function mean(values) {
  if (values.length === 0) return 0;
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

function median(values) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

// Least-squares slope of ln(value) on index over the last w values.
// Only values > 0 contribute a point; fewer than 3 points -> 0.
function logSlope(daily, w) {
  const seg = daily.slice(-w);
  const xs = [];
  const ys = [];
  for (let i = 0; i < seg.length; i++) {
    if (seg[i] > 0) {
      xs.push(i);
      ys.push(Math.log(seg[i]));
    }
  }
  if (xs.length < 3) return 0;
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    num += dx * (ys[i] - my);
    den += dx * dx;
  }
  if (den === 0) return 0;
  return num / den;
}

function sum(values) {
  let s = 0;
  for (const v of values) s += v;
  return s;
}

// ---------------------------------------------------------------------------
// Features for one game, in the order of WEIGHTS.
// ---------------------------------------------------------------------------
function features(game) {
  const d = Array.isArray(game.daily_visits) ? game.daily_visits : [];
  const n = d.length;
  const visits = typeof game.visits === "number" ? game.visits : 0;
  const favorites =
    typeof game.favorites === "number" ? game.favorites : 0;
  const sess =
    typeof game.avg_session_min === "number" ? game.avg_session_min : 0;
  const age =
    typeof game.days_since_release === "number"
      ? game.days_since_release
      : 1;

  const last3 = mean(d.slice(-3));
  const last7 = mean(d.slice(-7));
  const first7 = mean(d.slice(0, 7));
  const last7Seg = d.slice(-7);

  const logLast3 = Math.log(last3 + 1);
  const slope7 = logSlope(d, 7);
  const slope14 = logSlope(d, 14);
  const growthRatio = Math.log((last7 + 1) / (first7 + 1));
  const favr = visits > 0 ? favorites / visits : 0;
  const logAge = Math.log(Math.max(1, age));
  const ageGt60 = age > 60 ? 1 : 0;

  let spike = 1;
  const med7 = median(last7Seg);
  if (med7 > 0 && last7Seg.length > 0) {
    spike = Math.max(...last7Seg) / med7;
  }

  const logVisits = visits > 0 ? Math.log(visits) : 0;
  let nz = 0;
  for (const v of d) if (v > 0) nz++;
  const lastOverLast7 =
    last7 > 0 && n > 0 ? d[n - 1] / last7 : 1;
  const need = (BREAKOUT_VISITS - visits) / 30;
  const logLast3OverNeed = Math.log((last3 + 1) / Math.max(1, need));
  let above = 0;
  for (const v of last7Seg) if (v > first7) above++;
  const consistency =
    last7Seg.length > 0 ? above / last7Seg.length : 0;

  return [
    logLast3,
    slope7,
    slope14,
    growthRatio,
    favr,
    sess,
    logAge,
    ageGt60,
    spike,
    logVisits,
    nz,
    lastOverLast7,
    logLast3OverNeed,
    consistency,
  ];
}

function breakoutProbability(game) {
  const f = features(game);
  let z = INTERCEPT;
  for (let i = 0; i < WEIGHTS.length; i++) {
    const [coef, mu, sd] = WEIGHTS[i];
    z += coef * ((f[i] - mu) / sd);
  }
  // Numerically safe sigmoid.
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

// ---------------------------------------------------------------------------
// Ranking
// ---------------------------------------------------------------------------
function rankGames(games) {
  // Platform drift: sum of every game's last-3-days totals over the sum of
  // its first-3-days totals (k = min(3, n) days at each end). A weak week
  // means nothing breaks out, so answer with an empty list.
  let lastSum = 0;
  let firstSum = 0;
  for (const g of games) {
    const d = Array.isArray(g.daily_visits) ? g.daily_visits : [];
    const k = Math.min(3, d.length);
    lastSum += sum(d.slice(-k));
    firstSum += sum(d.slice(0, k));
  }
  if (firstSum <= 0 || lastSum / firstSum < DRIFT_GATE) return [];

  const seen = new Set();
  const scored = [];
  for (const g of games) {
    if (typeof g.id !== "string") continue;
    if (seen.has(g.id)) continue;
    seen.add(g.id);
    const visits = typeof g.visits === "number" ? g.visits : 0;
    if (visits >= ELIGIBLE_VISITS) continue;
    const p = breakoutProbability(g);
    if (p >= PROB_THRESHOLD) scored.push([g.id, p]);
  }
  scored.sort((a, b) => {
    if (b[1] !== a[1]) return b[1] - a[1];
    return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
  });
  return scored.slice(0, MAX_PICKS).map(([id]) => id);
}

// ---------------------------------------------------------------------------
// I/O
// ---------------------------------------------------------------------------
function resolveInput() {
  if (process.argv[2]) return { file: process.argv[2], id: null };
  const dir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const names = readdirSync(dir)
    .filter((name) => name.endsWith(".in"))
    .sort();
  if (names.length === 0) return { file: null, id: null };
  const file = join(dir, names[0]);
  return { file, id: basename(names[0], ".in") };
}

function resolveOutput(inputId) {
  if (process.argv[3]) return process.argv[3];
  const dir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const id = inputId || "answer";
  return join(dir, `${id}.out`);
}

function main() {
  let ranked = [];
  let inputId = null;
  try {
    const { file, id } = resolveInput();
    inputId = id;
    if (file) {
      const raw = readFileSync(file, "utf8");
      const snapshot = JSON.parse(raw);
      const games = Array.isArray(snapshot?.games) ? snapshot.games : [];
      ranked = rankGames(games);
    }
  } catch {
    ranked = [];
  }

  const outPath = resolveOutput(inputId);
  // Create only the output file's parent directory; never remove it.
  // dirname handles a bare filename (parent "."), which the old
  // slice-based code mangled into a wrong path.
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
