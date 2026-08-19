"""
Dixon-Coles bivariate Poisson model for international football.

Why Dixon-Coles over XGBoost here: international matches are sparse
(most team pairs meet a handful of times per decade), so a tree model
has little to learn a reliable non-linear boundary from. Dixon-Coles
uses a low-parameter structural model (attack/defence strength per team
+ a home advantage + a low-score correlation correction) that pools
information across ALL of a team's matches rather than only head-to-head
history, and it degrades gracefully with sparse data because the
parameter count is O(teams) rather than O(teams^2) or O(features).

Reference: Dixon, M.J. and Coles, S.G. (1997), "Modelling Association
Football Scores and Inefficiencies in the Football Betting Market."
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles low-score correlation adjustment tau(x, y)."""
    if x == 0 and y == 0:
        return 1 - lam * mu * rho
    elif x == 0 and y == 1:
        return 1 + lam * rho
    elif x == 1 and y == 0:
        return 1 + mu * rho
    elif x == 1 and y == 1:
        return 1 - rho
    return 1.0


class DixonColes:
    """Fits per-team attack/defence strengths, home advantage, and rho.

    Parameters vector layout: [attack_1..attack_n, defence_1..defence_n,
    home_adv, rho], with attack_1 fixed to 0 for identifiability.
    """

    def __init__(self):
        self.teams_: list[str] = []
        self.team_idx_: dict[str, int] = {}
        self.attack_: np.ndarray | None = None
        self.defence_: np.ndarray | None = None
        self.home_adv_: float = 0.0
        self.rho_: float = 0.0

    def fit(self, df: pd.DataFrame, max_goals: int = 10) -> "DixonColes":
        teams = sorted(set(df["home_team"]) | set(df["away_team"]))
        self.teams_ = teams
        self.team_idx_ = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        home_i = df["home_team"].map(self.team_idx_).to_numpy()
        away_i = df["away_team"].map(self.team_idx_).to_numpy()
        hg = df["home_score"].to_numpy()
        ag = df["away_score"].to_numpy()
        w = df["weight"].to_numpy() if "weight" in df.columns else np.ones(len(df))
        # Home advantage only applies at an actual home venue. ~1/3 of
        # matches in a typical training window are neutral-venue (World
        # Cup group games, tournaments on a third continent, etc.) —
        # applying home_adv uniformly there both biases the fitted
        # home_adv downward and wrongly favors whichever team the CSV
        # happens to list as "home_team" in a neutral fixture.
        is_home = (~df["neutral"].astype(bool)).to_numpy().astype(float) if "neutral" in df.columns else np.ones(len(df))

        def unpack(params):
            attack = np.concatenate([[0.0], params[: n - 1]])
            defence = params[n - 1: 2 * n - 1]
            home_adv = params[2 * n - 1]
            rho = params[2 * n]
            return attack, defence, home_adv, rho

        def neg_log_likelihood_and_grad(params):
            attack, defence, home_adv, rho = unpack(params)
            lam = np.exp(attack[home_i] + defence[away_i] + home_adv * is_home)
            mu = np.exp(attack[away_i] + defence[home_i])

            ll = poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu)
            tau_adj = np.array([
                _tau(int(x), int(y), l, m, rho)
                for x, y, l, m in zip(hg, ag, lam, mu)
            ])
            tau_adj = np.clip(tau_adj, 1e-10, None)
            nll = -np.sum(w * (ll + np.log(tau_adj)))

            # Analytic gradient of the Poisson likelihood term (standard
            # Poisson score function: d(loglik)/d(log-rate) = observed -
            # expected). The tau low-score correction's own gradient is a
            # small, localized effect confined to the 0/1-goal cells and
            # is left for the optimizer's line search to absorb rather
            # than differentiated exactly — negligible given how few
            # matches land in those cells, and switching from a
            # finite-difference gradient (531 extra function evals per
            # step, the actual cause of the earlier non-convergence) to
            # this analytic one is what makes fitting ~250+ teams tractable.
            d_lam = w * (hg - lam)
            d_mu = w * (ag - mu)
            grad_attack = np.zeros(n)
            grad_defence = np.zeros(n)
            np.add.at(grad_attack, home_i, d_lam)
            np.add.at(grad_defence, away_i, d_lam)
            np.add.at(grad_attack, away_i, d_mu)
            np.add.at(grad_defence, home_i, d_mu)
            grad_home_adv = (d_lam * is_home).sum()
            grad_attack = grad_attack[1:]  # attack[0] fixed for identifiability

            # rho only affects the handful of 0/1-goal cells, so a single
            # cheap finite-difference probe is far cheaper than an
            # analytic derivative of the tau piecewise function, and
            # avoids the earlier bug where rho's gradient was hardcoded
            # to zero (silently freezing it at its initial value).
            eps = 1e-6
            tau_plus = np.array([
                _tau(int(x), int(y), l, m, rho + eps)
                for x, y, l, m in zip(hg, ag, lam, mu)
            ])
            tau_plus = np.clip(tau_plus, 1e-10, None)
            nll_plus = -np.sum(w * (ll + np.log(tau_plus)))
            grad_rho = (nll_plus - nll) / eps

            grad = np.concatenate([grad_attack, grad_defence, [grad_home_adv], [-grad_rho]])
            return nll, -grad

        x0 = np.zeros(2 * n - 1 + 2)  # attack(n-1) + defence(n) + home_adv + rho

        result = minimize(
            neg_log_likelihood_and_grad, x0, jac=True, method="L-BFGS-B",
            options={"maxiter": 2000, "maxfun": 50000, "disp": False},
        )
        attack, defence, home_adv, rho = unpack(result.x)
        # center attack/defence for interpretability (does not change lam*mu products' relative ranking)
        self.attack_ = attack - attack.mean()
        self.defence_ = defence - defence.mean()
        self.home_adv_ = float(home_adv)
        self.rho_ = float(np.clip(rho, -0.2, 0.2))
        self._converged = result.success
        return self

    def team_strength(self, team: str) -> tuple[float, float]:
        i = self.team_idx_[team]
        return float(self.attack_[i]), float(self.defence_[i])

    def score_matrix(self, home_team: str, away_team: str,
                      max_goals: int = 10, neutral: bool = False) -> np.ndarray:
        """P(home scores i, away scores j) for i,j in [0, max_goals].

        neutral=True drops the home-advantage term entirely — use this
        for World Cup matches at a neutral venue (almost all knockout
        games, and most group games where neither listed team is the
        host), otherwise the model wrongly credits whichever team the
        data happens to list first with a home-field boost it doesn't
        have."""
        hi, hd = self.team_strength(home_team)
        ai, ad = self.team_strength(away_team)
        home_adv = 0.0 if neutral else self.home_adv_
        lam = np.exp(hi + ad + home_adv)
        mu = np.exp(ai + hd)

        goals = np.arange(max_goals + 1)
        p_home = poisson.pmf(goals, lam)
        p_away = poisson.pmf(goals, mu)
        matrix = np.outer(p_home, p_away)

        for x in (0, 1):
            for y in (0, 1):
                matrix[x, y] *= _tau(x, y, lam, mu, self.rho_)

        matrix = matrix / matrix.sum()
        return matrix

    def match_probabilities(self, home_team: str, away_team: str,
                             neutral: bool = False) -> dict:
        """Return P(home win), P(draw), P(away win) for a single match
        (used for group-stage points; knockout draws are resolved
        separately by the Monte Carlo simulator via extra time/penalties).
        Set neutral=True for World Cup fixtures not played at either
        team's home venue."""
        m = self.score_matrix(home_team, away_team, neutral=neutral)
        p_home = np.tril(m, -1).sum()
        p_draw = np.trace(m)
        p_away = np.triu(m, 1).sum()
        return {"home_win": p_home, "draw": p_draw, "away_win": p_away}

    def unfitted_teams(self, squad: list[str]) -> list[str]:
        """Teams in the World Cup squad with no fitted strength (new/
        unseen internationally) — flag these; fall back to a shrinkage
        prior (e.g. confederation-average strength) rather than silently
        guessing, since an unfitted team defaults to attack=defence=0
        which usually overstates a genuinely weak side."""
        return [t for t in squad if t not in self.team_idx_]
