"""
Small real-odds sample for the de-vig calibration benchmark (ticket #2).

Odds below are hand-sourced from FanDuel/DraftKings lines as reported by
CBS Sports, Yahoo Sports, and FOX Sports coverage of each match (closest
pre-kickoff line available in each article). This is a small sample (4
matches) by necessity — no free API exposes historical WC2026 odds, so
this was manually collected rather than automated. Treat any de-vig
comparison built on this as directionally indicative, not statistically
powered; do not overclaim "beats the market" from n=4.

All four matches were neutral-venue (World Cup knockout games), so
"home_team"/"away_team" below just reflects this dataset's CSV column
order, not an actual home advantage — matches model.py's neutral=True
handling.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from dixon_coles import DixonColes
from data_loader import add_time_weights
from calibration import de_vig, brier_score, log_loss, compare_models

# home_odds/draw_odds/away_odds are American odds as quoted; converted
# to decimal inline. Source noted per row.
MATCHES = [
    {
        "stage": "Round of 16", "date": "2026-07-06",
        "home_team": "Portugal", "away_team": "Spain",
        "home_score": 0, "away_score": 1,
        # DraftKings: Spain -110 / Portugal +310 / Draw +260 (CBS Sports/VegasInsider)
        "home_odds_american": 310, "draw_odds_american": 260, "away_odds_american": -110,
    },
    {
        "stage": "Quarterfinal", "date": "2026-07-11",
        "home_team": "Argentina", "away_team": "Switzerland",
        "home_score": 3, "away_score": 1,
        # FanDuel: Argentina -145 / Switzerland +490 / Draw +260 (CBS Sports)
        "home_odds_american": -145, "draw_odds_american": 260, "away_odds_american": 490,
    },
    {
        "stage": "Semifinal", "date": "2026-07-14",
        "home_team": "France", "away_team": "Spain",
        "home_score": 0, "away_score": 2,
        # FanDuel: France +135 / Spain +220 / Draw +210 (Yahoo Sports, latest pre-match)
        "home_odds_american": 135, "draw_odds_american": 210, "away_odds_american": 220,
    },
    {
        "stage": "Semifinal", "date": "2026-07-15",
        "home_team": "England", "away_team": "Argentina",
        "home_score": 1, "away_score": 2,
        # FanDuel 3-way moneyline: England +180 / Draw +180 / Argentina +190
        "home_odds_american": 180, "draw_odds_american": 180, "away_odds_american": 190,
    },
]


def american_to_decimal(odds: int) -> float:
    if odds > 0:
        return 1 + odds / 100
    return 1 + 100 / abs(odds)


def main():
    print("1. Refitting pre-tournament model (same as backtest_wc2026.py)...")
    df_all = pd.read_csv("../data/results.csv", parse_dates=["date"])
    df_train = df_all[(df_all["date"] < "2026-06-11") & (df_all["date"] >= "2020-01-01")]
    df_train = df_train.dropna(subset=["home_score", "away_score"]).copy()
    df_train["home_score"] = df_train["home_score"].astype(int)
    df_train["away_score"] = df_train["away_score"].astype(int)
    df_train = add_time_weights(df_train, half_life_days=730, reference_date="2026-06-11")
    model = DixonColes().fit(df_train)
    print(f"   Converged: {model._converged}")

    rows = []
    for m in MATCHES:
        h_dec = american_to_decimal(m["home_odds_american"])
        d_dec = american_to_decimal(m["draw_odds_american"])
        a_dec = american_to_decimal(m["away_odds_american"])
        market_home, market_draw, market_away = de_vig(h_dec, d_dec, a_dec)

        model_probs = model.match_probabilities(m["home_team"], m["away_team"], neutral=True)

        y_true = 1 if m["home_score"] > m["away_score"] else 0

        rows.append({
            "stage": m["stage"], "date": m["date"],
            "match": f"{m['home_team']} vs {m['away_team']}",
            "actual_score": f"{m['home_score']}-{m['away_score']}",
            "market_home_win_prob": market_home,
            "model_home_win_prob": model_probs["home_win"],
            "market_prob": market_home,   # aligned to y_true = home win indicator
            "elo_prob": np.nan,           # no Elo baseline wired up yet — left blank, not faked
            "y_true": y_true,
        })

    df = pd.DataFrame(rows)
    df["model_prob"] = df["model_home_win_prob"]
    print()
    print("=== Real match-level comparison (n=4, hand-sourced odds) ===")
    print(df[["stage", "match", "actual_score", "market_home_win_prob", "model_home_win_prob", "y_true"]]
          .to_string(index=False))

    y = df["y_true"].to_numpy()
    market_p = df["market_prob"].to_numpy()
    model_p = df["model_prob"].to_numpy()
    coin = np.full(len(y), 0.5)

    print()
    print("=== Brier / log-loss on this n=4 sample ===")
    print(f"{'Source':<20}{'Brier':>10}{'LogLoss':>10}")
    print(f"{'De-vigged market':<20}{brier_score(y, market_p):>10.4f}{log_loss(y, market_p):>10.4f}")
    print(f"{'Dixon-Coles model':<20}{brier_score(y, model_p):>10.4f}{log_loss(y, model_p):>10.4f}")
    print(f"{'Coin flip':<20}{brier_score(y, coin):>10.4f}{log_loss(y, coin):>10.4f}")
    print()
    print("n=4 — this is a directional sanity check, not a powered claim. Do not")
    print("report 'beats the market' from this sample size alone; it only tells you")
    print("whether the model's predictions were in the right neighborhood as the")
    print("market's on these four specific matches.")

    df.to_csv("../outputs/market_odds_sample.csv", index=False)
    print()
    print("Saved to outputs/market_odds_sample.csv")


if __name__ == "__main__":
    main()
