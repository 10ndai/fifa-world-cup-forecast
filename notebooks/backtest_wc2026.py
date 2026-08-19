"""
Real backtest: fit Dixon-Coles on everything BEFORE the World Cup kicked
off (2026-06-11), then evaluate its predictions against what actually
happened in the tournament. This is a genuine held-out test, not a
synthetic one — the model never sees a single 2026 WC score during fitting.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from dixon_coles import DixonColes
from data_loader import load_results, add_time_weights
from calibration import brier_score, log_loss, reliability_table

CUTOFF = "2026-06-11"

print("1. Loading real historical results (fit window: last 6 years, pre-tournament)...")
df_all = pd.read_csv("../data/results.csv", parse_dates=["date"])
df_train = df_all[df_all["date"] < CUTOFF].copy()
df_train = df_train[df_train["date"] >= "2020-01-01"]
df_train = df_train.dropna(subset=["home_score", "away_score"])
df_train["home_score"] = df_train["home_score"].astype(int)
df_train["away_score"] = df_train["away_score"].astype(int)
df_train = add_time_weights(df_train, half_life_days=730, reference_date=CUTOFF)
print(f"   Training matches: {len(df_train)} (from {df_train['date'].min().date()} to {df_train['date'].max().date()})")

print("2. Fitting Dixon-Coles on pre-tournament data only...")
model = DixonColes().fit(df_train)
print(f"   Converged: {model._converged}, rho={model.rho_:.3f}, home_adv={model.home_adv_:.3f}")

print("3. Loading actual World Cup 2026 matches as held-out test set...")
wc26 = df_all[(df_all["tournament"] == "FIFA World Cup") & (df_all["date"] >= CUTOFF)].copy()
wc26_played = wc26.dropna(subset=["home_score", "away_score"]).copy()
print(f"   Played matches: {len(wc26_played)} / {len(wc26)} (final not yet in dataset)")

unfitted = model.unfitted_teams(sorted(set(wc26["home_team"]) | set(wc26["away_team"])))
print(f"   Teams with no pre-tournament rating (cold start): {unfitted if unfitted else 'none'}")

print("4. Scoring model's pre-tournament predictions against real results...")
rows = []
for _, row in wc26_played.iterrows():
    h, a = row["home_team"], row["away_team"]
    if h not in model.team_idx_ or a not in model.team_idx_:
        continue  # skip cold-start teams — no fair prediction possible
    probs = model.match_probabilities(h, a, neutral=bool(row["neutral"]))
    y_true = 1 if row["home_score"] > row["away_score"] else 0
    rows.append({
        "date": row["date"], "home_team": h, "away_team": a,
        "home_score": row["home_score"], "away_score": row["away_score"],
        "model_home_win_prob": probs["home_win"], "model_draw_prob": probs["draw"],
        "y_true": y_true,
    })

results_df = pd.DataFrame(rows)
print(f"   Scored {len(results_df)} matches (excluded {len(wc26_played) - len(results_df)} cold-start matches)")

y_true = results_df["y_true"].to_numpy()
y_prob = results_df["model_home_win_prob"].to_numpy()

print()
print("=== CALIBRATION RESULTS: pre-tournament model vs actual World Cup 2026 ===")
print(f"Brier score: {brier_score(y_true, y_prob):.4f}  (0.25 = uninformative 50/50 baseline)")
print(f"Log loss:    {log_loss(y_true, y_prob):.4f}")
print()
print("Reliability table (predicted home-win probability vs observed frequency):")
print(reliability_table(y_true, y_prob, n_bins=5).to_string(index=False))

results_df.to_csv("../outputs/wc2026_backtest.csv", index=False)
print()
print("Saved match-level predictions to outputs/wc2026_backtest.csv")

# Coin-flip and constant-base-rate baselines for comparison
coin = np.full(len(y_true), 0.5)
base_rate = np.full(len(y_true), y_true.mean())
print()
print("=== Baseline comparison ===")
print(f"{'Model':<25}{'Brier':>10}{'LogLoss':>10}")
print(f"{'Dixon-Coles':<25}{brier_score(y_true, y_prob):>10.4f}{log_loss(y_true, y_prob):>10.4f}")
print(f"{'Coin flip (50/50)':<25}{brier_score(y_true, coin):>10.4f}{log_loss(y_true, coin):>10.4f}")
print(f"{'Constant base rate':<25}{brier_score(y_true, base_rate):>10.4f}{log_loss(y_true, base_rate):>10.4f}")
