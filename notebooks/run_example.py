"""
End-to-end smoke test using synthetic data (no real CSV needed to verify
the pipeline runs). Swap `make_synthetic_results()` for
`data_loader.load_results('data/results.csv')` once you have the Kaggle
CSV in place.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from dixon_coles import DixonColes
from monte_carlo import Group, run_tournament
from data_loader import add_time_weights
from calibration import brier_score, log_loss, reliability_table


def make_synthetic_results(teams: list[str], n_matches: int = 3000, seed: int = 1) -> pd.DataFrame:
    """Generates plausible fake match history so the pipeline can be
    smoke-tested without downloading the real Kaggle dataset first."""
    rng = np.random.default_rng(seed)
    true_strength = {t: rng.normal(0, 0.6) for t in teams}
    rows = []
    dates = pd.date_range("2022-01-01", "2026-06-01", periods=n_matches)
    for i in range(n_matches):
        home, away = rng.choice(teams, size=2, replace=False)
        lam = np.exp(true_strength[home] + 0.25)
        mu = np.exp(true_strength[away])
        hs = rng.poisson(lam)
        as_ = rng.poisson(mu)
        rows.append({
            "date": dates[i], "home_team": home, "away_team": away,
            "home_score": hs, "away_score": as_,
            "tournament": "Friendly", "neutral": False,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Real format is 12 groups of 4 = 48 teams, with the 8 best third-
    # placed teams joining the 24 group winners/runners-up -> 32.
    teams = [f"Team {i:02d}" for i in range(48)]

    print("1. Generating synthetic match history (replace with real Kaggle CSV)...")
    df = make_synthetic_results(teams)
    df = add_time_weights(df, half_life_days=730)

    print("2. Fitting Dixon-Coles model...")
    model = DixonColes().fit(df)
    print(f"   Converged: {model._converged}, rho={model.rho_:.3f}, home_adv={model.home_adv_:.3f}")

    print(f"3. Sample match probabilities ({teams[0]} vs {teams[1]}):")
    print("  ", model.match_probabilities(teams[0], teams[1]))

    print("4. Running Monte Carlo tournament (1000 sims, 12 groups of 4)...")
    groups = [Group(f"Group {chr(65+i)}", teams[i*4:(i+1)*4]) for i in range(12)]
    result = run_tournament(model, groups, n_sims=1000)
    print(result.summary(top_n=10))

    print("5. Calibration sanity check on held-out synthetic matches...")
    y_true = (df["home_score"] > df["away_score"]).astype(int).to_numpy()[:200]
    model_probs = np.array([
        model.match_probabilities(h, a)["home_win"]
        for h, a in zip(df["home_team"][:200], df["away_team"][:200])
    ])
    print(f"   Brier score: {brier_score(y_true, model_probs):.4f}")
    print(f"   Log loss:    {log_loss(y_true, model_probs):.4f}")
    print(reliability_table(y_true, model_probs, n_bins=5))
