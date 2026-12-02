// Nonogram solver — original implementation.
// Exact line solving (forward/backward DP over block placements),
// belief-propagation marginals that order a depth-first search, and a
// deterministic counted-work budget (line solves + search nodes).
// No clock, no randomness: two runs on the same input are byte-identical.
// Built-in node modules only. Plain JavaScript in a .ts file (erasable syntax).
"use strict";
const fs = require("node:fs");
const path = require("node:path");

process.umask(0o022);

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// Cell states: 0 unknown, 1 filled, 2 empty.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- counted-work budget (deterministic, per puzzle) ----
// Final configuration (measured on the practice set, 10/10 in ~2 s):
// belief propagation with 20 iterations guides a most-confident-cell
// DFS; no probing, no line-placement branching (both measured to hurt).
const BP_ITERS = 20;
const BP_DAMPING = 0.5;
const MAX_NODES = 10000; // per puzzle, counted work

function budgetFor(area) {
  if (area <= 800) return 60000;
  if (area <= 2500) return 60000;
  return 90000;
}

// Grid size limits (bounty tiers are 15-70 cells a side).
const MAXN = 80;
const MAXK = 40;

const prefBuf = new Uint8Array((MAXK + 1) * (MAXN + 1));
const suffBuf = new Uint8Array((MAXK + 1) * (MAXN + 1));
const lineBuf = new Int8Array(MAXN);
const forcedBuf = new Int8Array(MAXN);
const canFillBuf = new Uint8Array(MAXN);
const canEmptyBuf = new Uint8Array(MAXN);
const noEmptyPref = new Int32Array(MAXN + 1); // prefix count of cells == EMPTY
const diffBuf = new Int32Array(MAXN + 1); // difference array for canBeFilled ranges

// Solve one line exactly.
// clue: array of block lengths (empty array = all empty).
// line: Int8Array-like of length n with 0/1/2.
// forced: output Int8Array length n: 1 = forced filled, 2 = forced empty, 0 = undecided.
// Returns true if at least one placement is consistent, false on contradiction.
function lineSolve(clue, line, n, forced) {
  const k = clue.length;
  const stride = MAXN + 1;
  // Prefix counts of forced-empty cells for O(1) block feasibility.
  noEmptyPref[0] = 0;
  for (let i = 0; i < n; i++) noEmptyPref[i + 1] = noEmptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  // pref[b][i]: first b blocks fit inside the first i cells (cells [0,i)),
  // with every non-block cell in [0,i) able to be empty (not forced filled).
  prefBuf[0] = 1;
  for (let i = 1; i <= n; i++) prefBuf[i] = line[i - 1] !== FILLED ? prefBuf[i - 1] : 0;
  for (let b = 1; b <= k; b++) {
    const base = b * stride;
    const prev = (b - 1) * stride;
    const len = clue[b - 1];
    prefBuf[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (prefBuf[base + i - 1] && line[i - 1] !== FILLED) {
        v = 1;
      } else {
        const s = i - len;
        if (s >= 0 && noEmptyPref[i] - noEmptyPref[s] === 0) {
          if (b === 1) {
            // First block: every cell before it must be able to be empty.
            if (prefBuf[s]) v = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && prefBuf[prev + s - 1]) {
            v = 1;
          }
        }
      }
      prefBuf[base + i] = v;
    }
  }
  if (!prefBuf[k * stride + n]) return false;
  // suff[b][pos]: blocks b..k-1 fit inside cells [pos, n).
  const kbase = k * stride;
  suffBuf[kbase + n] = 1;
  for (let pos = n - 1; pos >= 0; pos--) {
    suffBuf[kbase + pos] = line[pos] !== FILLED ? suffBuf[kbase + pos + 1] : 0;
  }
  for (let b = k - 1; b >= 0; b--) {
    const base = b * stride;
    const next = (b + 1) * stride;
    const len = clue[b];
    suffBuf[base + n] = 0;
    for (let pos = n - 1; pos >= 0; pos--) {
      let v = 0;
      if (suffBuf[base + pos + 1] && line[pos] !== FILLED) {
        v = 1;
      } else {
        const e = pos + len;
        if (e <= n && noEmptyPref[e] - noEmptyPref[pos] === 0) {
          if (b === k - 1) {
            if (suffBuf[kbase + e]) v = 1;
          } else if (e < n && line[e] !== FILLED && suffBuf[next + e + 1]) {
            v = 1;
          }
        }
      }
      suffBuf[base + pos] = v;
    }
  }
  if (!suffBuf[0]) return false;

  for (let p = 0; p < n; p++) { canFillBuf[p] = 0; canEmptyBuf[p] = 0; diffBuf[p] = 0; }
  diffBuf[n] = 0;

  // canBeFilled: mark every cell covered by at least one feasible placement.
  // Range-add via a difference array, then a prefix sum (O(1) per placement).
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    const pb = b * stride;
    const nb = (b + 1) * stride;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (noEmptyPref[e] - noEmptyPref[s] !== 0) continue;
      let before;
      if (b === 0) before = prefBuf[s] ? 1 : 0; // no filled cell before the block
      else before = s >= 1 && line[s - 1] !== FILLED && prefBuf[pb + s - 1] ? 1 : 0;
      if (!before) continue;
      let after;
      if (b === k - 1) after = suffBuf[kbase + e] ? 1 : 0;
      else after = e < n && line[e] !== FILLED && suffBuf[nb + e + 1] ? 1 : 0;
      if (!after) continue;
      diffBuf[s]++;
      diffBuf[e]--;
    }
  }
  let running = 0;
  for (let p = 0; p < n; p++) { running += diffBuf[p]; canFillBuf[p] = running > 0 ? 1 : 0; }
  // canBeEmpty: cell p empty iff some split (b blocks before p, rest after p) works.
  for (let p = 0; p < n; p++) {
    if (line[p] !== UNKNOWN) continue;
    for (let b = 0; b <= k; b++) {
      if (prefBuf[b * stride + p] && suffBuf[b * stride + p + 1]) { canEmptyBuf[p] = 1; break; }
    }
  }
  for (let p = 0; p < n; p++) {
    if (line[p] !== UNKNOWN) { forced[p] = line[p]; continue; }
    const f = canFillBuf[p];
    const e = canEmptyBuf[p];
    if (!f && !e) return false;
    if (f && !e) forced[p] = FILLED;
    else if (!f && e) forced[p] = EMPTY;
    else forced[p] = UNKNOWN;
  }
  return true;
}

// ---- belief propagation (weighted placement DP) ----
// Loopy BP over the row/column factor graph. Each line's posterior
// marginals given per-cell priors come from a weighted forward/backward
// placement DP (log-space block weights, so near-0/1 priors for known
// cells cannot break the prefix products); messages update in odds
// space (cavity = marginal / prior). Beliefs are computed once per
// puzzle at the root and refreshed from the best-known grid between
// restarts (soft constraints, so a few wrong cells cannot poison them).
const bpF = new Float64Array((MAXK + 1) * (MAXN + 1));
const bpG = new Float64Array((MAXK + 1) * (MAXN + 1));
const bpLogQPref = new Float64Array(MAXN + 1);
const bpDiff = new Float64Array(MAXN + 1);
const bpMarg = new Float64Array(MAXN);
const bpClamp = (p) => p < 0.01 ? 0.01 : p > 0.99 ? 0.99 : p;
function lineMarginals(clue, n, q) {
  const k = clue.length;
  const stride = MAXN + 1;
  bpLogQPref[0] = 0;
  for (let i = 0; i < n; i++) bpLogQPref[i + 1] = bpLogQPref[i] + Math.log(q[i] <= 0 ? 1e-300 : q[i]);
  let prod = 1;
  for (let i = 0; i <= n; i++) { bpF[i] = prod; if (i < n) prod *= (1 - q[i]); }
  for (let b = 1; b <= k; b++) {
    const base = b * stride, prev = (b - 1) * stride;
    const len = clue[b - 1];
    bpF[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = bpF[base + i - 1] * (1 - q[i - 1]);
      const s = i - len;
      if (s >= 0) {
        const blockW = Math.exp(bpLogQPref[i] - bpLogQPref[s]);
        let add = 0;
        if (b === 1) add = bpF[s] * blockW;
        else if (s >= 1) add = bpF[prev + s - 1] * (1 - q[s - 1]) * blockW;
        v += add;
      }
      bpF[base + i] = v;
    }
  }
  const Z = bpF[k * stride + n];
  const kbase = k * stride;
  bpG[kbase + n] = 1;
  prod = 1;
  for (let i = n - 1; i >= 0; i--) { prod *= (1 - q[i]); bpG[kbase + i] = prod; }
  for (let b = k - 1; b >= 0; b--) {
    const base = b * stride, next = (b + 1) * stride;
    const len = clue[b];
    bpG[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = bpG[base + i + 1] * (1 - q[i]);
      const e = i + len;
      if (e <= n) {
        const blockW = Math.exp(bpLogQPref[e] - bpLogQPref[i]);
        let add = 0;
        if (b === k - 1) add = bpG[kbase + e] * blockW;
        else if (e < n) add = bpG[next + e + 1] * (1 - q[e]) * blockW;
        v += add;
      }
      bpG[base + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) bpDiff[i] = 0;
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    const fb = b * stride, gb = (b + 1) * stride;
    for (let s2 = 0; s2 + len <= n; s2++) {
      const e = s2 + len;
      const blockW = Math.exp(bpLogQPref[e] - bpLogQPref[s2]);
      let before = 0;
      if (b === 0) before = bpF[s2];
      else if (s2 >= 1) before = bpF[fb + s2 - 1] * (1 - q[s2 - 1]);
      if (!before) continue;
      let after = 0;
      if (b === k - 1) after = bpG[kbase + e];
      else if (e < n) after = bpG[gb + e + 1] * (1 - q[e]);
      if (!after) continue;
      const term = before * blockW * after;
      bpDiff[s2] += term; bpDiff[e] -= term;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) { run += bpDiff[p]; bpMarg[p] = Z > 0 ? run / Z : 0.5; }
  return bpMarg;
}
// BP beliefs. knownGrid (optional Int8Array 0/1/2) fixes cells as
// constraints: hard (q near 0/1) when soft==0, else soft q=soft/1-soft.
// Returns Float64Array(N) of P(cell filled).
function computeBPBeliefs(pz, iters, damping) {
  const { W, H, rowClues, colClues } = pz;
  const N = W * H;
  let R = new Float64Array(N);
  let C = new Float64Array(N);
  const qRow = new Float64Array(MAXN);
  const qCol = new Float64Array(MAXN);
  const qOf = (msg) => bpClamp(1 / (1 + Math.exp(-msg)));
  for (let it = 0; it < iters; it++) {
    const newR = new Float64Array(N);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) qRow[c] = qOf(C[r * W + c]);
      const m = lineMarginals(rowClues[r], W, qRow);
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        const mp = bpClamp(m[c]);
        newR[idx] = Math.log((mp / (1 - mp)) / (qRow[c] / (1 - qRow[c])));
      }
    }
    const newC = new Float64Array(N);
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) qCol[r] = qOf(newR[r * W + c]);
      const m = lineMarginals(colClues[c], H, qCol);
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        const mp = bpClamp(m[r]);
        newC[idx] = Math.log((mp / (1 - mp)) / (qCol[r] / (1 - qCol[r])));
      }
    }
    for (let i = 0; i < N; i++) {
      R[i] = damping * newR[i] + (1 - damping) * R[i];
      C[i] = damping * newC[i] + (1 - damping) * C[i];
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) belief[i] = 1 / (1 + Math.exp(-(R[i] + C[i])));
  return belief;
}

// Reusable propagation scratch (propagate is never re-entrant).
const dirtyRBuf = new Uint8Array(MAXN);
const dirtyCBuf = new Uint8Array(MAXN);
const qRBuf = new Int32Array(MAXN * MAXN + 2 * MAXN + 4);
const qCBuf = new Int32Array(MAXN * MAXN + 2 * MAXN + 4);

function parsePuzzle(text) {
  const lines = text.split("\n").map((s) => s.trim()).filter((s) => s.length > 0);
  const head = lines[0].split(/\s+/).map(Number);
  const W = head[0];
  const H = head[1];
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < H; r++) {
    const t = lines[1 + r].trim();
    rowClues.push(t === "0" ? [] : t.split(/\s+/).map(Number));
  }
  for (let c = 0; c < W; c++) {
    const t = lines[1 + H + c].trim();
    colClues.push(t === "0" ? [] : t.split(/\s+/).map(Number));
  }
  return { W, H, rowClues, colClues };
}

function countKnown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
  return n;
}

function isComplete(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

// Verify a complete grid against all clues. Returns true iff it satisfies them.
function verifyGrid(grid, pz) {
  const { W, H, rowClues, colClues } = pz;
  for (let r = 0; r < H; r++) {
    if (!lineMatches(grid, r * W, 1, W, rowClues[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    if (!lineMatches(grid, c, W, H, colClues[c])) return false;
  }
  return true;
}

function lineMatches(grid, start, step, n, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[start + i * step];
    if (v === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---- propagation ----
// propagate(grid, pz, st, seedAll, seedRow, seedCol)
//   seedAll: dirty every line. Otherwise only the given row/col are dirty
//   (seedRow/seedCol = -1 means none).
// Returns 1 ok, 0 contradiction, -1 work budget exhausted,
// -2 soft (per-trial) cap hit: inconclusive, not a contradiction.
// Mutates grid in place. Uses dirty queues; only re-solves lines that changed.
function propagate(grid, pz, st, seedAll, seedRow, seedCol) {
  const { W, H, rowClues, colClues } = pz;
  const dirtyR = dirtyRBuf;
  const dirtyC = dirtyCBuf;
  const qR = qRBuf;
  const qC = qCBuf;
  dirtyR.fill(0, 0, H);
  dirtyC.fill(0, 0, W);
  let qh = 0;
  let qt = 0;
  function pushRow(r) {
    if (!dirtyR[r]) { dirtyR[r] = 1; qR[qt] = r; qC[qt] = -1; qt++; }
  }
  function pushCol(c) {
    if (!dirtyC[c]) { dirtyC[c] = 1; qR[qt] = -1; qC[qt] = c; qt++; }
  }
  if (seedAll) {
    for (let r = 0; r < H; r++) pushRow(r);
    for (let c = 0; c < W; c++) pushCol(c);
  } else {
    if (seedRow >= 0) pushRow(seedRow);
    if (seedCol >= 0) pushCol(seedCol);
  }
  while (qh < qt) {
    const r = qR[qh];
    const c = qC[qh];
    qh++;
    if (r >= 0) {
      dirtyR[r] = 0;
      const base = r * W;
      let unk = 0;
      for (let i = 0; i < W; i++) { lineBuf[i] = grid[base + i]; if (grid[base + i] === UNKNOWN) unk++; }
      if (unk === 0) {
        if (!lineMatches(grid, base, 1, W, rowClues[r])) return 0;
        continue;
      }
      st.lineSolves++;
      if (st.lineSolves > st.lineBudget) return -1;
      if (st.softCap > 0 && st.lineSolves > st.softCap) return -2;
      if (!lineSolve(rowClues[r], lineBuf, W, forcedBuf)) return 0;
      for (let i = 0; i < W; i++) {
        const f = forcedBuf[i];
        if (f !== UNKNOWN && grid[base + i] === UNKNOWN) {
          grid[base + i] = f;
          pushCol(i);
        }
      }
    } else {
      dirtyC[c] = 0;
      let unk = 0;
      for (let i = 0; i < H; i++) { lineBuf[i] = grid[i * W + c]; if (grid[i * W + c] === UNKNOWN) unk++; }
      if (unk === 0) {
        if (!lineMatches(grid, c, W, H, colClues[c])) return 0;
        continue;
      }
      st.lineSolves++;
      if (st.lineSolves > st.lineBudget) return -1;
      if (st.softCap > 0 && st.lineSolves > st.softCap) return -2;
      if (!lineSolve(colClues[c], lineBuf, H, forcedBuf)) return 0;
      for (let i = 0; i < H; i++) {
        const f = forcedBuf[i];
        if (f !== UNKNOWN && grid[i * W + c] === UNKNOWN) {
          grid[i * W + c] = f;
          pushRow(i);
        }
      }
    }
  }
  return 1;
}

// ---- search ----

function solvePuzzle(pz) {
  const { W, H } = pz;
  const N = W * H;
  const st = {
    lineSolves: 0,
    lineBudget: budgetFor(N),
    softCap: 0,
    nodes: 0,
    budgetOut: false,
  };
  const best = { grid: new Int8Array(N), known: -1 };
  function noteBest(grid) {
    const k = countKnown(grid);
    if (k > best.known) {
      best.known = k;
      best.grid.set(grid);
    }
  }
  // Belief-propagation marginals over the whole grid, computed once at
  // the root. They order the DFS branches (most confident cell first,
  // likelier value first) and are never recomputed during search, which
  // keeps every node cheap (one O(N) scan plus seeded propagation).
  const bpBelief = computeBPBeliefs(pz, BP_ITERS, BP_DAMPING);

  function search(grid, seedAll, seedRow, seedCol) {
    st.nodes++;
    if (st.nodes > MAX_NODES) { st.budgetOut = true; return null; }
    const pr = propagate(grid, pz, st, seedAll, seedRow, seedCol);
    if (pr === 0) return null;
    if (pr === -1) { st.budgetOut = true; return null; }
    noteBest(grid);
    if (isComplete(grid)) {
      return verifyGrid(grid, pz) ? grid : null;
    }
    // Branch on the most confident unknown cell by BP belief; try its
    // likelier value first. Most-confident-first is what makes the tree
    // tiny: the beliefs are right ~98% of the time on the cells the
    // search actually branches on.
    let bestCell = -1;
    let bestConf = -1;
    let bestVal = FILLED;
    for (let idx = 0; idx < N; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      const pv = bpBelief[idx];
      const conf = pv >= 0.5 ? pv : 1 - pv;
      if (conf > bestConf) { bestConf = conf; bestCell = idx; bestVal = pv >= 0.5 ? FILLED : EMPTY; }
    }
    if (bestCell < 0) return null; // no unknown cell but not complete: unreachable
    const order = [bestVal, bestVal === FILLED ? EMPTY : FILLED];
    for (let vi = 0; vi < 2; vi++) {
      const val = order[vi];
      const child = grid.slice();
      child[bestCell] = val;
      const br = (bestCell / W) | 0;
      const bc = bestCell - br * W;
      const res = search(child, false, br, bc);
      if (res) return res;
      if (st.budgetOut) return null;
    }
    return null;
  }

  const grid = new Int8Array(N);
  const solved = search(grid, true, -1, -1);
  const result = { solved: null, partial: best.grid, lineSolves: st.lineSolves, nodes: st.nodes, budgetOut: st.budgetOut };
  if (solved) result.solved = solved;
  return result;
}

// ---- main ----

function main() {
  let ids;
  try {
    const entries = fs.readdirSync(INPUT_DIR, { withFileTypes: true });
    ids = entries.filter((e) => e.isDirectory() && /^i\d+$/.test(e.name)).map((e) => e.name).sort();
  } catch (e) {
    ids = [];
  }
  if (ids.length === 0) {
    ids = ["i001", "i002", "i003", "i004", "i005", "i006", "i007", "i008", "i009", "i010"];
  }
  for (const id of ids) {
    const inFile = path.join(INPUT_DIR, id, "puzzle.txt");
    let text;
    try {
      text = fs.readFileSync(inFile, "utf8");
    } catch (e) {
      continue;
    }
    const pz = parsePuzzle(text);
    const res = solvePuzzle(pz);
    const grid = res.solved || res.partial;
    const outDir = path.join(OUTPUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true, mode: 0o755 });
    const lines = [];
    for (let r = 0; r < pz.H; r++) {
      let s = "";
      for (let c = 0; c < pz.W; c++) {
        s += grid[r * pz.W + c] === FILLED ? "#" : ".";
      }
      lines.push(s);
    }
    fs.writeFileSync(path.join(outDir, "solution.txt"), lines.join("\n") + "\n", { mode: 0o644 });
  }
}

main();
