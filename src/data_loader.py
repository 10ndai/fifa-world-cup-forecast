"""
Data loading and preparation for the World Cup forecasting model.

Expected input: the Kaggle "International football results from 1872 to 2026"
CSV (or equivalent), with columns:
    date, home_team, away_team, home_score, away_score, tournament,
    city, country, neutral

Download: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
(the maintained fork extends this through 2026 — check for the latest version).
"""

from __future__ import annotations

import pandas as pd
import numpy as np


REQUIRED_COLUMNS = [
    "date", "home_team", "away_team", "home_score", "away_score",
    "tournament", "neutral",
]


def load_results(csv_path: str, min_date: str = "2010-01-01") -> pd.DataFrame:
    """Load and lightly clean the historical results CSV.

    Parameters
    ----------
    csv_path : path to the results CSV.
    min_date : drop matches before this date — Dixon-Coles should be fit
        on a rolling recent window, not 150 years of history, since team
        strength is non-stationary and old matches carry little signal.
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")

    df = df[df["date"] >= pd.Timestamp(min_date)].copy()
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)

    return df.reset_index(drop=True)


def add_time_weights(df: pd.DataFrame, half_life_days: float = 730.0,
                      reference_date: str | None = None) -> pd.DataFrame:
    """Exponential time-decay weight per match (Dixon-Coles xi parameter).

    More recent matches get more weight when fitting attack/defence
    strengths — a team's true strength drifts over a World Cup cycle.
    """
    ref = pd.Timestamp(reference_date) if reference_date else df["date"].max()
    age_days = (ref - df["date"]).dt.days.clip(lower=0)
    decay_rate = np.log(2) / half_life_days
    df = df.copy()
    df["weight"] = np.exp(-decay_rate * age_days)
    return df


def team_index(df: pd.DataFrame) -> dict:
    """Map team names to a stable integer index for the model matrices."""
    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    return {team: i for i, team in enumerate(teams)}


def load_squads(squads_csv: str) -> list[str]:
    """Load the confirmed 48-team World Cup squad list (one name per row)."""
    return pd.read_csv(squads_csv, header=None)[0].tolist()
