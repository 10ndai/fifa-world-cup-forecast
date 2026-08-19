"""
Calibration is the headline feature of this project, not raw accuracy.

A model that says "70% win probability" should be right about 70% of
the time across all such predictions — that's a falsifiable, honest
claim a naive "who will win" model doesn't make. This module benchmarks
the Dixon-Coles model against:
    1. de-vigged bookmaker implied probabilities (the standard the
       model should be compared to — beating a coin flip is trivial,
       beating the market is the real bar)
    2. a naive Elo-based baseline
    3. a coin flip / uniform baseline

Metrics: Brier score, log-loss, and a reliability diagram (predicted
probability bucket vs observed frequency).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between predicted probability and binary outcome.
    Lower is better; 0 is perfect, 0.25 is what a constant 50% predictor
    scores against a 50/50 true process."""
    return float(np.mean((y_prob - y_true) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def de_vig(home_odds: float, draw_odds: float, away_odds: float) -> tuple[float, float, float]:
    """Convert decimal bookmaker odds to de-vigged (overround-removed)
    implied probabilities. Raw 1/odds sums to >1 (the bookmaker's
    margin); dividing by that sum gives a fair comparison baseline."""
    raw = np.array([1 / home_odds, 1 / draw_odds, 1 / away_odds])
    return tuple(raw / raw.sum())


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Bucket predictions into probability bins and compare predicted
    mean vs observed frequency per bin — the data behind a reliability
    diagram plot."""
    bins = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_low": bins[b],
            "bin_high": bins[b + 1],
            "n": int(mask.sum()),
            "predicted_mean": float(y_prob[mask].mean()),
            "observed_freq": float(y_true[mask].mean()),
        })
    return pd.DataFrame(rows)


def elo_baseline_probability(elo_home: float, elo_away: float,
                              home_advantage: float = 100.0) -> float:
    """Standard Elo win-probability formula, with a fixed home-advantage
    rating bump (~100 Elo points is the common football convention)."""
    diff = (elo_away) - (elo_home + home_advantage)
    return 1 / (1 + 10 ** (diff / 400))


def compare_models(results_df: pd.DataFrame) -> pd.DataFrame:
    """results_df must have columns: y_true (1 if home won else 0),
    model_prob, market_prob, elo_prob. Returns a summary table.
    Note: for a three-outcome market (home/draw/away) this treats each
    as its own binary calibration target — do this once per outcome
    class and stack the results for a full picture, rather than
    collapsing to a single home-win/not split, which throws away the
    draw-probability calibration entirely."""
    coin_flip = np.full(len(results_df), 0.5)
    rows = []
    for label, probs in [
        ("Dixon-Coles model", results_df["model_prob"]),
        ("De-vigged market", results_df["market_prob"]),
        ("Elo baseline", results_df["elo_prob"]),
        ("Coin flip", coin_flip),
    ]:
        y = results_df["y_true"].to_numpy()
        p = np.asarray(probs)
        rows.append({
            "model": label,
            "brier": brier_score(y, p),
            "log_loss": log_loss(y, p),
        })
    return pd.DataFrame(rows).sort_values("brier")
