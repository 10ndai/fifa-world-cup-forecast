"""
Real validation of the ET/penalty-shootout model (ticket #5), same method
as backtest_wc2026.py: fit Dixon-Coles on everything before the 2026 World
Cup kicked off, then check its predictions against what actually happened
in the tournament's knockout stage. Zero external data needed — this only
uses data/results.csv, already in the repo.

What this validates: monte_carlo._resolve_knockout simulates extra time as
a fresh Poisson score draw (max_goals=4) and only reaches penalties if that
draw is ALSO level. The probability of a shootout is therefore an emergent
property of the model, not a hardcoded rate — this script checks whether
that emergent rate matches reality. It does NOT validate the penalty-kick
win-probability sigmoid itself (real per-shootout winner data is too sparse
at n=4 to fit anything against; see Known simplifications).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from dixon_coles import DixonColes
from data_loader import add_time_weights
from calibration import brier_score, log_loss

CUTOFF = "2026-06-11"

print("1. Fitting Dixon-Coles on pre-tournament data only (same as backtest_wc2026.py)...")
df_all = pd.read_csv("../data/results.csv", parse_dates=["date"])
df_train = df_all[(df_all["date"] < CUTOFF) & (df_all["date"] >= "2020-01-01")].copy()
df_train = df_train.dropna(subset=["home_score", "away_score"])
df_train["home_score"] = df_train["home_score"].astype(int)
df_train["away_score"] = df_train["away_score"].astype(int)
df_train = add_time_weights(df_train, half_life_days=730, reference_date=CUTOFF)
model = DixonColes().fit(df_train)
print(f"   Converged: {model._converged}")

print("2. Loading real World Cup 2026 knockout matches (R32 onward)...")
wc26 = df_all[(df_all["tournament"] == "FIFA World Cup") & (df_all["date"] >= "2026-06-28")].copy()
wc26 = wc26.dropna(subset=["home_score", "away_score"]).copy()
print(f"   Played knockout matches: {len(wc26)}")

rows = []
for _, row in wc26.iterrows():
    h, a = row["home_team"], row["away_team"]
    if h not in model.team_idx_ or a not in model.team_idx_:
        continue  # cold-start team, no fair prediction possible
    # P(level after regulation) -- full-strength Poisson draw
    reg_matrix = model.score_matrix(h, a, max_goals=10, neutral=True)
    p_level_reg = float(np.trace(reg_matrix))
    # Model's actual mechanism: given level after regulation, ET is a
    # fresh lower-scoring draw (max_goals=4); shootout iff that's ALSO level.
    et_matrix = model.score_matrix(h, a, max_goals=4, neutral=True)
    p_level_et = float(np.trace(et_matrix))
    p_shootout_model = p_level_reg * p_level_et

    actual_shootout = 1 if row["home_score"] == row["away_score"] else 0
    rows.append({
        "date": row["date"], "match": f"{h} vs {a}",
        "actual_score": f"{int(row['home_score'])}-{int(row['away_score'])}",
        "went_to_shootout": actual_shootout,
        "p_level_after_regulation": p_level_reg,
        "p_shootout_model": p_shootout_model,
    })

df = pd.DataFrame(rows)
print(f"   Scored {len(df)} matches (excluded {len(wc26) - len(df)} cold-start matches)")

print()
print("=== Real ET/penalty calibration check: pre-tournament model vs actual WC2026 knockouts ===")
print(df[["match", "actual_score", "went_to_shootout", "p_shootout_model"]].to_string(index=False))

y_true = df["went_to_shootout"].to_numpy()
y_prob = df["p_shootout_model"].to_numpy()
actual_rate = y_true.mean()
model_rate = y_prob.mean()

print()
print(f"Actual shootout rate (real WC2026 knockouts): {actual_rate:.1%} ({int(y_true.sum())}/{len(y_true)})")
print(f"Model's mean implied shootout probability:    {model_rate:.1%}")
print(f"Brier score (model P(shootout) vs actual):    {brier_score(y_true, y_prob):.4f}")
print(f"Log loss:                                     {log_loss(y_true, y_prob):.4f}")
print()
if model_rate < actual_rate * 0.7:
    print("Model substantially UNDER-predicts shootout frequency -- extra time is simulated")
    print("as 'too decisive' relative to what actually happened this tournament.")
elif model_rate > actual_rate * 1.3:
    print("Model substantially OVER-predicts shootout frequency relative to what actually")
    print("happened this tournament.")
else:
    print("Model's implied shootout rate is in the right neighborhood of what actually")
    print("happened -- n=27 is still a small sample for one tournament, treat as directional.")

df.to_csv("../outputs/et_penalty_validation.csv", index=False)
print()
print("Saved to outputs/et_penalty_validation.csv")
