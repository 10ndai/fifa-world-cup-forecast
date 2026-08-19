# World Cup 2026 Forecast — Dixon-Coles + Monte Carlo Bracket Simulation

**Headline claim: calibration, not accuracy.** Anyone can build a model
that picks winners. This one is built to be honest about its own
uncertainty — a 30% prediction should be right about 30% of the time —
and is benchmarked against a coin flip, an Elo baseline, and de-vigged
bookmaker odds. The odds benchmark currently runs on a small hand-sourced
sample (n=4 real matches, see Status/Known simplifications below) — it's
real data and the model wins on it, but it's a directional result, not
yet a statistically powered "beats the market" claim.

## Why this project, why now
Vanilla match-prediction is one of the most oversaturated ML portfolio
ideas that exists. The differentiators here:
1. **Method fit over method fashion** — Dixon-Coles (structural,
   low-parameter) over XGBoost, because international football data is
   too sparse per team-pair for a tree model to learn much beyond what
   a well-specified statistical model already captures.
2. **The 48-team format is genuinely under-modelled.** Most public
   tournament simulators were built for the old 32-team knockout.
   The 12-groups-of-4 + best-8-of-12-thirds structure changes the
   Round of 32 seeding math in a way barely anyone has shipped code for.
3. **Calibration as the headline metric**, not win/loss accuracy.

## Structure
```
src/
  data_loader.py   — load + clean historical results, time-decay weighting
  dixon_coles.py   — bivariate Poisson match model (attack/defence/rho/home_adv)
  monte_carlo.py   — group stage + 48-team knockout bracket simulator
  calibration.py   — Brier score, log-loss, reliability diagrams, de-vig, Elo baseline
notebooks/
  run_example.py   — end-to-end smoke test on synthetic data (no CSV needed)
  backtest_wc2026.py         — real backtest vs all played World Cup 2026 matches
  market_odds_calibration.py — de-vig benchmark vs a hand-sourced n=4 real-odds sample
  et_penalty_validation.py   — shootout-frequency check vs all 31 played WC2026 knockouts
data/              — put the real Kaggle results CSV + squad list here
tests/             — add pytest unit tests here (not yet populated)
outputs/           — generated charts / result tables land here
```

## Status
- [x] Dixon-Coles model — fits, converges (analytic gradient, ~250 teams, ~4s), produces sane match probabilities
- [x] Monte Carlo bracket simulator — full 48-team format (groups + R32 seeding + ET/penalties)
- [x] Calibration module — Brier, log-loss, reliability table, de-vig, Elo baseline
- [x] Real data wired in — `martj42/international_results`, pulled live via GitHub raw (49,520 matches, through 2026-07-19)
- [x] **Real backtest**: fit on everything before 2026-06-11, scored against all 103 played World Cup 2026
      matches as a genuine held-out test. Brier 0.183 vs 0.25 coin-flip baseline; log-loss 0.540 vs 0.693.
      Model beats the naive baseline clearly on data it never trained on.
- [x] Fixed a real correctness bug: home advantage was being applied to every match regardless of neutral
      venue (~1/3 of training data is neutral-venue). Now off for neutral fixtures both at fit time and
      prediction time.
- [x] Real R32 bracket seeding — FIFA's fixed 16-match Round of 32 template (4 runner-up-vs-runner-up
      pairs, 4 winner-vs-runner-up crossover pairs, 8 winner-vs-third-place slots keyed by group letter
      A-L). The 8 third-place slots are solved via bipartite matching each simulation rather than FIFA's
      literal 495-row Annex C lookup table (not available in machine-readable form) — see Known
      simplifications.
- [~] De-vig calibration benchmark — **partial**: `notebooks/market_odds_calibration.py`
      runs a real, hand-sourced sample of 4 knockout-stage matches (FanDuel/DraftKings
      closing lines via CBS Sports/Yahoo/FOX Sports betting previews) through
      `calibration.de_vig()`. Model beats the de-vigged market on this sample (Brier
      0.092 vs 0.129) but n=4 is a directional sanity check, not a powered claim — see
      Known simplifications. No free API exposes historical WC2026 odds (checked
      football-data.org, thestatsapi.com, The Odds API — all either lack odds on the
      free tier or gate historical data behind a paid plan), so expanding this sample
      means hand-sourcing more matches the same way.
- [x] Track quarterfinalist counts in `SimulationResult` (`quarterfinalist_counts`, surfaced as
      `quarterfinalist_pct` in `summary()`)
- [x] Group head-to-head tiebreaker (points/GD/GF among tied teams only, per FIFA's real rule) —
      fair-play/lots fallback still simplified, see Known simplifications
- [x] Fixed a second real correctness bug, same class as the one above but in the simulator
      instead of the fitting/prediction code: `monte_carlo.py` never threaded `neutral` through
      to `score_matrix` at all, so every simulated group and knockout match applied home
      advantage to whichever team happened to be listed first (confirmed material: ~7 percentage
      points of home-win probability on a test fit, not a rounding error). `run_tournament`,
      `simulate_group`, and `_resolve_knockout` now default to `neutral=True` throughout.
- [~] ET/penalty model — **partial**: `notebooks/et_penalty_validation.py` checks the
      shootout-frequency mechanism (not the penalty-kick win-probability sigmoid) against
      all 31 played WC2026 knockout matches, using the same pre-tournament-fit methodology
      as the main backtest. Also removed a dead, never-wired-in `P_GOES_TO_PENALTIES_GIVEN_LEVEL`
      constant found during this check. See Known simplifications for the result and why it
      wasn't used to recalibrate anything.
- [ ] Deployment: Streamlit app or GitHub Actions cron -> Chart.js on GitHub Pages

### Real backtest numbers (2026-07-19)
Model trained on 6,038 matches from 2020–2026-06-10 only (zero 2026 World Cup data seen).
Scored against all 103 played 2026 World Cup matches:

| Model | Brier | Log-loss |
|---|---|---|
| Dixon-Coles | 0.183 | 0.540 |
| Coin flip (50/50) | 0.250 | 0.693 |
| Constant base rate | 0.249 | 0.691 |

Model's pre-tournament-fit prediction for today's final (Spain vs Argentina, neutral venue):
Spain 26.6% / Draw 33.3% / Argentina 40.1% (90-minute probabilities — final is decided by
ET/penalties if level, per the Monte Carlo module's knockout logic).

### Market odds comparison — n=4 sample (not yet a powered claim)
Hand-sourced FanDuel/DraftKings closing lines for 4 knockout-stage matches (Portugal-Spain
R16, Argentina-Switzerland QF, France-Spain SF, England-Argentina SF), de-vigged and compared
to the same pre-tournament model used in the backtest above:

| Source | Brier | Log-loss |
|---|---|---|
| Dixon-Coles | 0.092 | 0.356 |
| De-vigged market | 0.129 | 0.438 |
| Coin flip (50/50) | 0.250 | 0.693 |

The model beat the de-vigged market on this sample. **n=4 is a sanity check, not a
statistically powered result** — treat it as "the model's predictions were in the right
neighborhood versus the market on these four matches," not as a validated "beats the
market" claim. Growing this into a real claim requires a much larger hand-sourced sample;
see Known simplifications.

### ET/penalty shootout-frequency check — n=31 real knockout matches (4 shootouts)
`monte_carlo._resolve_knockout` doesn't hardcode a shootout probability — it simulates
extra time as a fresh, lower-scoring Poisson draw and only reaches penalties if that draw
is *also* level, so the shootout rate is whatever emerges from the model's own team
strengths. Checked against all 31 played WC2026 knockout matches using the same
pre-tournament fit as the main backtest:

| | Rate |
|---|---|
| Actual (real WC2026 knockouts) | 12.9% (4/31) |
| Model's mean implied probability | 8.2% |

Brier 0.112, log-loss 0.378 on this binary sub-task. The model directionally
under-predicts shootout frequency, but **4 real shootout events is nowhere near enough to
responsibly fit a correction from** — doing so would mean tuning a global parameter to
match noise in 4 coin-flip-adjacent outcomes. Left as a documented, now-quantified gap
rather than patched with an unjustified fudge factor.

## Known simplifications (be upfront about these in the writeup)
- Group tiebreakers: points, then GD, then GF, then head-to-head record among the tied teams (FIFA's
  real rule). If a genuine cyclic tie survives head-to-head too (e.g. A beat B, B beat C, C beat A, all
  by the same scoreline), FIFA's next tiebreaker is fair-play (disciplinary) points — not modeled here,
  no card data — so we fall straight to a random "drawing of lots," which is FIFA's own final fallback.
- R32 bracket structure (winners/runners-up crossover pairs) matches FIFA's real fixed template, but
  the 8 third-place slots are filled via a constraint-respecting bipartite match each simulation rather
  than FIFA's literal 495-row Annex C lookup table, which isn't available in machine-readable form. Both
  approaches obey the same hard constraint (a team can't meet a group-mate before the QF); in
  combinations where more than one legal matching exists, ours may not pick the same one Annex C would.
- Extra-time is modeled as a shortened fresh Poisson draw at the same team strengths, not
  empirically fit to actual extra-time scoring rates. The resulting shootout-frequency rate
  this implies WAS checked against real data (see the results section above): on all 31
  played WC2026 knockout matches, the model's mean implied shootout probability (8.2%)
  undershoots the actual rate (12.9%, 4 real shootouts). Not corrected — 4 events is too
  small a sample to fit a global adjustment from without just tuning to noise.
- Penalty shootout win probability is a mild sigmoid on attack-rating difference — still an
  unvalidated placeholder. Real WC2026 gives only 4 shootout outcomes, nowhere near enough
  to fit or validate a per-team win-probability model against.
- `monte_carlo.py` treats every simulated match as neutral-venue (`neutral=True` throughout).
  Correct for the entire knockout bracket and ~33 of 36 group matches, but the 3 co-host
  nations (2026: USA, Mexico, Canada) do get a real home-advantage edge in their own group
  matches, which isn't modeled — `Group` carries no per-match venue info to key off.
- The de-vig market comparison is a hand-sourced n=4 sample (see above), not a systematic
  odds feed — no free API exposes historical World Cup 2026 odds. Checked and ruled out:
  football-data.org free tier (fixtures/results only, no odds), thestatsapi.com (the odds
  shown on its match pages are a static marketing example, not live data — real odds need
  their paid API), The Odds API (historical odds endpoint is paid-only; its free tier is
  live-odds-only, which can't retroactively price an already-played tournament). Treat any
  "beats the market" framing as directionally supported, not statistically established,
  until this sample grows.

## Data sources
- Kaggle: "International football results from 1872 to 2026" (or latest fork)
- eloratings.net — cross-check for team strength sanity
- FanDuel/DraftKings closing lines via CBS Sports/Yahoo/FOX Sports betting previews —
  hand-sourced, not automated (see Known simplifications); football-data.org's free tier
  and thestatsapi.com's public pages were checked and don't provide real odds data
- FBref — advanced stats if you want to extend beyond goals-only Dixon-Coles

## Quickstart
```bash
pip install -r requirements.txt
python notebooks/run_example.py
```
