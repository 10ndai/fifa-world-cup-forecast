# Bug report — issues found and fixed this session

Real correctness bugs, dead code, and investigation dead-ends found while working
through the "Known gaps" list in `CLAUDE.md`. Ordered by severity, not by when they
were found. Each entry says what actually broke, why, how it was fixed, and how the
fix was verified — not just "fixed X."

## 1. [Critical] Monte Carlo simulator never threaded `neutral` through to `score_matrix`

**Symptom:** Not visible from the outside — no crash, no obviously wrong output.
Found by reading `_resolve_knockout` while starting a different ticket (ET/penalty
validation) and noticing it never mentioned neutral venues anywhere.

**Root cause:** `DixonColes.score_matrix(...)` takes a `neutral: bool = False` kwarg
that zeros out home advantage for neutral-venue matches. `monte_carlo.py`'s simulation
functions (`_simulate_match_score`, `simulate_group`, `_resolve_knockout`,
`run_tournament`) called `score_matrix` without ever passing `neutral` at all —
confirmed by `grep -n neutral src/monte_carlo.py` returning zero matches. Every
simulated group match and every knockout match (R32 through Final) silently applied
home advantage to whichever team happened to be listed first as `team_a`/`home_team`,
even though almost every World Cup knockout match is neutral-venue.

This is exactly the bug class `CLAUDE.md` already warned about ("Neutral-venue
handling is fixed... If you add new data sources or prediction paths, thread the
`neutral` flag through") — except it turned out CLAUDE.md's claim was itself half
true: the fix had only ever been applied in `dixon_coles.py`'s fit/predict methods
and the `backtest_wc2026.py` notebook, never in the simulator.

**Impact, quantified:** Compared `model.match_probabilities('Team 00', 'Team 01',
neutral=True)` vs `neutral=False` on the same fitted model — 28.0% vs 35.4% home win
probability, a ~7.4 percentage point swing (`home_adv_ ≈ 0.233` on that fit). This
biased every simulated match in `run_tournament`'s champion/finalist/semifinalist/
quarterfinalist percentages, which is the actual headline output of the Monte Carlo
module. `backtest_wc2026.py` was unaffected — it calls `match_probabilities` directly
with `neutral=bool(row["neutral"])`.

**Fix:** Added `neutral: bool = True` parameters to `_simulate_match_score`,
`simulate_group`, `_resolve_knockout`, and `run_tournament` in `src/monte_carlo.py`,
threading the value through every `score_matrix`/`_simulate_match_score` call site,
including the extra-time score draw inside `_resolve_knockout` (a second, easy-to-miss
call site in the same function). Default is `True` because the entire knockout bracket
and the large majority of group matches are genuinely neutral-venue; the exception (the
3 co-host nations' own group matches) isn't modeled since `Group` carries no per-match
venue info — documented as a known simplification rather than silently ignored.

**Verification:**
- `notebooks/run_example.py` smoke test still passes end-to-end after the change.
- Re-ran the `neutral=True` vs `neutral=False` probability comparison above to confirm
  the fix has a real, non-trivial effect (not a no-op).
- Grepped the whole repo for every `score_matrix(` / `match_probabilities(` call site
  afterward to confirm no other path was still missing the flag (two remain in
  `run_example.py`'s synthetic smoke test, which has no real venue semantics to model —
  left as-is intentionally).

## 2. Dead code: `P_GOES_TO_PENALTIES_GIVEN_LEVEL` constant defined but never used

**Symptom:** None visible — this is a silent no-op, found by inspection while
building the ET/penalty validation notebook.

**Root cause:** `monte_carlo.py` defined `P_GOES_TO_PENALTIES_GIVEN_LEVEL = 0.55` with
a comment citing an informal ~50% real-world shootout rate, but `_resolve_knockout`
never referenced the constant anywhere (confirmed via `grep`). The actual mechanism —
simulate a fresh, lower-scoring extra-time score draw and only reach penalties if that
draw is *also* level — makes the shootout probability an emergent property of the
model instead, so the constant was leftover from an earlier design that was never
wired in, or never wired in at all.

**Impact:** Misleading, not incorrect — a reader could reasonably assume this constant
was doing something.

**Fix:** Removed the constant entirely rather than force-wiring it in. Building a
validation script (below) showed the emergent mechanism's real shootout rate (8.2% on
real WC2026 matches) is itself measurably below the ~50-55% the constant cited (12.9%
actual) — but with only 4 real shootout events in the whole tournament, hard-coding
*either* number in would mean fitting a global parameter to 4 data points. Documented
the gap instead of papering over it with an unjustified fudge factor.

**Verification:** `grep -rn P_GOES_TO_PENALTIES_GIVEN_LEVEL` across the repo returns
nothing after the removal. Smoke test still passes.

## 3. Dead code: unused `stage_counts` variable in `run_tournament`

**Symptom:** None — assigned, never read.

**Root cause:** Leftover from before quarterfinalist tracking was added; the list
(`[round_of_16_counts, None, semifinalist_counts, finalist_counts]`) was never
consumed anywhere in the loop, which writes to `result.<tier>_counts` directly.

**Fix:** Deleted the line while adding `quarterfinalist_counts` tracking in the same
function, since leaving it would have made it doubly wrong (stale *and* unused).

**Verification:** Smoke test passes; `quarterfinalist_pct` appears correctly in
`SimulationResult.summary()` output with sane monotonic values (champion% ≤
finalist% ≤ semifinalist% ≤ quarterfinalist% ≤ round_of_16% per team).

---

## Investigation dead-ends (not codebase bugs — recorded so they aren't re-investigated)

### A. Apparent runaway performance during an 8000-simulation stress test

While stress-testing the new R32 bracket-assignment code, a background run of
`run_tournament(n_sims=8000)` was still running after ~10 minutes, well past when it
should have finished. A follow-up timing script showed wildly inconsistent numbers
(50 sims: 443s, 200 sims: 31s, 500 sims: 44s) that looked like a real bug — possibly
a worst-case blowup in the new bipartite-matching backtracking code
(`_match_thirds_to_slots`).

**Turned out to be:** resource contention from the still-shutting-down 8000-sim
process competing for CPU with the new timing script, not a bug. Confirmed by:
checking `tasklist` for stray `python.exe` processes (none, after the fact), then
re-running the exact same timing script in isolation — it came back consistent and
roughly linear (~0.08s/sim: 50 sims 4.04s, 200 sims 16.06s, 500 sims 41.20s).
Separately timed `_match_thirds_to_slots` alone across all 495 possible group
combinations: 0.08s total, 2ms worst case — confirmed it was never the bottleneck.

**Lesson:** don't diagnose a timing anomaly while a related background process is
still winding down; re-test in isolation before concluding there's a bug.

### B. `thestatsapi.com` appeared to offer free odds for all WC2026 fixtures — it doesn't

While sourcing data for the de-vig calibration ticket, a web search summary claimed
"all 104 fixtures of the 2026 FIFA World Cup are available as JSON at
thestatsapi.com/world-cup/data/fixtures.json... with odds from Bet365, Pinnacle,
Paddy Power, Betfair Sportsbook." Fetching the JSON directly showed no odds fields at
all. A follow-up fetch of an individual match page did show what looked like a real
odds object (`{"home": "2.10", "draw": "3.30", "away": "3.40"}`), but grepping the raw
HTML showed it was a static example embedded in the page's FAQ/marketing copy
("real odds require their paid API, 7-day free trial") — not live per-match data, and
almost certainly the same example string on every match page.

**Lesson:** an AI web-search summary and even an AI page-summary can both describe
data that isn't actually there, especially for numeric claims — always verify by
fetching the raw response/HTML directly (`curl` + `grep`) before trusting a summary
of it, particularly before it feeds into a quantitative claim like a calibration
benchmark.
