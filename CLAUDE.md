# CLAUDE.md

Context for Claude Code picking up this repo. Read this before touching anything.

## What this is
A World Cup 2026 forecasting portfolio project. Two modeling layers:
1. **Dixon-Coles bivariate Poisson** (`src/dixon_coles.py`) — per-team attack/defence
   strength + home advantage + low-score correlation (rho), fit by maximum likelihood
   with an analytic gradient.
2. **Monte Carlo bracket simulator** (`src/monte_carlo.py`) — plays out the full 48-team
   knockout format thousands of times to get champion/finalist/semifinalist probabilities.

The headline feature is **calibration**, not accuracy (`src/calibration.py`) — the claim
is "when the model says 30%, it's right about 30% of the time," benchmarked against
de-vigged bookmaker odds, an Elo baseline, and a coin flip. Beating a coin flip is
trivial; beating the market is the actual bar. Lead with this framing in any writeup,
README, or presentation — don't slide back into a plain "predicts winners" pitch.

## Why Dixon-Coles over a tree model (XGBoost/LightGBM)
International football data is sparse per team-pair — most teams meet a handful of
times per decade. A structural model with O(teams) parameters pools information across
all of a team's matches; a tree model has too little head-to-head data to learn a
reliable non-linear boundary from. Don't "upgrade" to gradient boosting without a good
reason — it's not obviously better here, it's differently wrong.

## Current state (verified, not aspirational)
- Data: real dataset (`data/results.csv`), pulled from
  `https://raw.githubusercontent.com/martj42/international_results/master/results.csv`
  (kaggle.com itself isn't fetchable in some sandboxed environments — this GitHub mirror
  is the same data and is fetchable). 49,520 matches through 2026-07-19, includes all
  104 2026 World Cup fixtures (final's score may still be NA depending on when you pull).
- Model fits in ~4s on ~250 teams using an **analytic gradient** — do not revert to
  `scipy.optimize.minimize` without `jac=True`. The finite-difference version does not
  converge in reasonable time at this parameter count (531 params) — this was a real
  bug that ate significant iteration time to catch. If you touch the gradient math and
  `model._converged` comes back `False`, that regression is back — treat it as blocking.
- **Real backtest already run** (`notebooks/backtest_wc2026.py`): fit on all matches
  before 2026-06-11 (zero 2026 World Cup data in training), scored against the 103
  played World Cup matches as genuine held-out data. Brier 0.183 vs 0.25 coin-flip
  baseline, log-loss 0.540 vs 0.693. This is the strongest evidence in the repo that
  the model works — don't let a rebuild silently lose this comparison.
- **Neutral-venue handling is fixed** — home advantage is zeroed out for neutral
  fixtures, both at fit time (`is_home` mask in `dixon_coles.py`) and at prediction
  time (`neutral=` kwarg on `score_matrix`/`match_probabilities`). ~1/3 of training
  matches are neutral-venue; getting this wrong silently biases every prediction
  involving a "home" team that isn't actually playing at home (i.e. most World Cup
  knockout games). If you add new data sources or prediction paths, thread the
  `neutral` flag through — don't let it default to `False` implicitly for a World
  Cup fixture. This bit twice: `dixon_coles.py`'s fit/predict methods got it right
  early on, but `monte_carlo.py`'s simulator (`simulate_group`, `_resolve_knockout`,
  `run_tournament`) went unnoticed for a while and called `score_matrix` without the
  kwarg at all — confirmed material (~7 points of home-win probability on a test
  fit), not cosmetic. Now fixed with `neutral=True` defaults threaded end to end.
  If you add another prediction path, grep the whole repo for `score_matrix(` and
  `match_probabilities(` and check every call site passes `neutral` explicitly —
  don't trust a partial fix elsewhere in the codebase to mean this is handled.

## Known gaps — pick up here
In priority order for making this a genuinely shippable portfolio piece:

1. **Done.** R32 bracket seeding now uses FIFA's real fixed pairing template (16
   matches keyed by group letter A-L: 4 runner-up-vs-runner-up pairs, 4
   winner-vs-runner-up crossovers, 8 winner-vs-third-place slots), not a random
   shuffle. The 8 third-place slots are resolved via a constraint-respecting
   bipartite match each simulation rather than FIFA's literal 495-row Annex C
   lookup table (not available in machine-readable form) — see README's Known
   simplifications for the gap between the two.
2. **Live bookmaker odds — partial.** `notebooks/market_odds_calibration.py` wires
   `calibration.de_vig()` up to a real, hand-sourced sample of 4 knockout-stage matches
   (FanDuel/DraftKings closing lines via CBS Sports/Yahoo/FOX Sports betting previews).
   On this n=4 sample the model beats the de-vigged market (Brier 0.092 vs 0.129) — but
   n=4 is a directional sanity check, not a powered claim. Do not report "beats the
   market" as an established result off this sample size alone. Checked and ruled out
   as free automatable sources: football-data.org free tier (fixtures/results only, no
   odds), thestatsapi.com (odds shown on match pages are a static marketing example, not
   live data — real odds require their paid API), The Odds API (historical odds endpoint
   is paid-only, free tier is live-odds-only and useless for an already-played
   tournament). Expanding this sample means hand-sourcing more matches the same way;
   there is no shortcut currently available.
3. **Done.** `SimulationResult.quarterfinalist_counts` is tracked and surfaced as
   `quarterfinalist_pct` in `summary()`.
4. **Done.** Group standings now break ties on (points, GD, GF) using head-to-head
   record among the tied teams only (FIFA's real rule), falling back to a random
   "drawing of lots" for a genuine residual tie since fair-play/disciplinary data
   isn't modeled — see README's Known simplifications.
5. **Extra-time and penalty models — partially checked, still placeholders.**
   `notebooks/et_penalty_validation.py` validates the shootout-frequency mechanism (ET
   is a fresh lower-scoring Poisson draw; shootout happens iff that draw is ALSO level)
   against all 31 played WC2026 knockout matches, same pre-tournament-fit methodology as
   the main backtest. Finding: model's mean implied shootout probability (8.2%) undershoots
   the real rate (12.9%, 4 actual shootouts) — directionally under-predicts, but 4 real
   events is too small to fit a correction from without just tuning to noise, so left
   uncorrected. Also found and removed a dead `P_GOES_TO_PENALTIES_GIVEN_LEVEL = 0.55`
   constant in `monte_carlo.py` that was never actually wired into `_resolve_knockout` —
   pure dead code, not a live fallback. The penalty-kick win-probability sigmoid itself
   remains completely unvalidated (only 4 real shootout winners exist, nowhere near enough
   to fit or check a win-probability model against). Fine to leave as a documented
   simplification; not fine to present as calibrated.
6. **No deployment.** This is a local-only repo right now. Streamlit is the faster
   path; GitHub Actions cron + Chart.js on GitHub Pages is the stronger portfolio
   narrative (demonstrates CI/automation, not just modeling) but slower to build.
   Ask which one before starting — it changes the shape of the remaining work.

## Structure
```
src/
  data_loader.py   — load + clean results, time-decay weighting, neutral flag passthrough
  dixon_coles.py   — the model. Analytic gradient. neutral= kwarg on prediction methods.
  monte_carlo.py   — group stage + 48-team knockout bracket simulator
  calibration.py   — Brier, log-loss, reliability table, de-vig, Elo baseline
notebooks/
  run_example.py       — smoke test on synthetic data, no CSV needed, run this first
                          after any change to confirm nothing's structurally broken
  backtest_wc2026.py   — the real validation run against actual World Cup 2026 results.
                          Re-run this after any model change and compare the Brier/
                          log-loss numbers to the baseline above — a regression here
                          is the single most important thing to catch.
  market_odds_calibration.py — de-vig benchmark against a hand-sourced n=4 sample of
                          real knockout-stage odds (see Known gaps #2). Small sample by
                          necessity, not a systematic feed — don't cite its result as a
                          powered "beats the market" claim.
  et_penalty_validation.py — checks the ET/penalty shootout-frequency mechanism against
                          all 31 played WC2026 knockouts (see Known gaps #5). Doesn't
                          validate the penalty win-probability sigmoid — only 4 real
                          shootout outcomes exist, too few to fit or check against.
data/
  results.csv      — real match history, see source URL above
outputs/
  wc2026_backtest.csv — match-level predictions from the last backtest run
tests/             — empty, no unit tests exist yet
```

## Working conventions for this repo
- Before changing `dixon_coles.py`'s fitting logic, run `notebooks/backtest_wc2026.py`
  first to get a baseline, make the change, re-run, and diff the Brier/log-loss numbers.
  Silent regressions here are the main risk in this codebase.
- Keep `notebooks/run_example.py` passing on synthetic data as a fast smoke test before
  touching the slower real-data backtest.
- This project's differentiator is being upfront about its own limitations — when you
  fix something, update the README's "Known simplifications" list rather than deleting
  it; when you leave something unfixed, don't let the README imply it's handled.
- pip installs need `--break-system-packages` in this environment.
