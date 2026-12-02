# nonogram-solver-01

A fast, deterministic nonogram solver written in TypeScript for the
[make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty
"Build the best nonogram solver, 2 December 2026".

`main.ts` answers a whole set of 10 puzzles in one run: exact line solving
(forward/backward DP over block placements) to a fixed point, singleton
probing at every search node, and depth-first search on the most constrained
cell. The search budget is counted work (line solves / nodes), never the
wall clock, so two runs produce byte-identical output.

Run: `node main.ts` (Node 22+). It reads `/input/<id>/puzzle.txt` and
writes `/output/<id>/solution.txt` for every instance in the set.
