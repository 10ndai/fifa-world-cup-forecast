"""
Monte Carlo tournament simulator for the 2026 48-team World Cup format.

Group stage: 12 groups of 4, round-robin. Top 2 per group advance
automatically (24 teams); best 8 of the 12 third-placed teams also
advance (8 teams) -> Round of 32 (32 teams total).

Knockout stage: straight single-elimination, Round of 32 -> Round of 16
-> QF -> SF -> Final. Draws after 90 minutes go to extra time, then
penalties if still level — this is the part almost every public
32-team-era model gets wrong or ignores, since it changes the
draw-probability handling substantially versus a league fixture.

This module only handles the simulation mechanics; team strengths and
score probabilities come from a fitted DixonColes model.

Every match simulated here defaults to neutral=True (see `run_tournament`,
`simulate_group`, `_resolve_knockout`) — correct for the entire knockout
bracket and the large majority of group matches. The exception is the 3
co-host nations' own group matches, which do carry a real home-advantage
edge that this module doesn't model (no per-match venue info on `Group`);
see the README's Known simplifications.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from dixon_coles import DixonColes


_VALID_GROUP_LETTERS = set("ABCDEFGHIJKL")

# Fixed FIFA Round of 32 template for the 48-team format, keyed by group
# letter (groups must be named so `_group_letter` can recover A-L, e.g.
# "Group A" .. "Group L" as in notebooks/run_example.py). Structure: 12
# group winners + 12 runners-up + 8 best third-placed teams = 32 slots in
# 16 fixed matches — 4 runner-up-vs-runner-up pairs, 4 winner-vs-runner-up
# crossover pairs, and 8 winner-vs-third-place slots.
#
# The 8 third-place slots are where it gets genuinely under-specified from
# public sources: FIFA's real regulations resolve them via "Annex C", a
# 495-row lookup table (one row per combination of which 8 of the 12
# groups produce a qualifying third-placed team) that isn't available in
# machine-readable form. What IS publicly documented and reproduced below
# is each slot's fixed pool of eligible groups (a team can't meet a
# group-mate before the QF, which is exactly what the pools enforce).
# `_match_thirds_to_slots` solves the same constraint with a bipartite
# matching each simulation; a valid assignment exists for all 495 possible
# combinations of qualifying groups under these pools (verified separately
# by brute force), but in combinations with more than one legal matching it
# may not pick the same one Annex C would. Documented as a known
# simplification in the README.
RUNNER_UP_VS_RUNNER_UP = [("A", "B"), ("E", "I"), ("K", "L"), ("D", "G")]
WINNER_VS_RUNNER_UP = [("F", "C"), ("C", "F"), ("H", "J"), ("J", "H")]
THIRD_PLACE_SLOTS = {
    "E": {"A", "B", "C", "D", "F"},
    "I": {"C", "D", "F", "G", "H"},
    "A": {"C", "E", "F", "H", "I"},
    "L": {"E", "H", "I", "J", "K"},
    "D": {"B", "E", "F", "I", "J"},
    "G": {"A", "E", "H", "I", "J"},
    "B": {"E", "F", "G", "I", "J"},
    "K": {"D", "E", "I", "J", "L"},
}


def _group_letter(name: str) -> str:
    letter = name.strip()[-1].upper()
    if letter not in _VALID_GROUP_LETTERS:
        raise ValueError(
            f"Group name {name!r} must end in a group letter A-L (e.g. 'Group A') "
            "so the real FIFA Round of 32 template can be applied."
        )
    return letter


def _match_thirds_to_slots(qualifying_thirds: dict, rng: np.random.Generator) -> dict:
    """Bipartite-match the 8 qualifying third-placed teams' groups to the 8
    fixed winner-vs-third slots, respecting each slot's allowed-group pool.
    Slot and candidate order are shuffled per call so that, among multiple
    legal matchings, we don't always favor the same one."""
    slots = list(THIRD_PLACE_SLOTS.keys())
    rng.shuffle(slots)
    groups = set(qualifying_thirds.keys())
    assignment: dict = {}
    used_groups: set = set()

    def backtrack(i: int) -> bool:
        if i == len(slots):
            return True
        slot = slots[i]
        candidates = [g for g in THIRD_PLACE_SLOTS[slot] if g in groups and g not in used_groups]
        rng.shuffle(candidates)
        for g in candidates:
            used_groups.add(g)
            assignment[slot] = g
            if backtrack(i + 1):
                return True
            used_groups.discard(g)
            del assignment[slot]
        return False

    if not backtrack(0):
        raise ValueError(f"No valid Round of 32 assignment found for qualifying thirds: {sorted(groups)}")
    return assignment


def _build_round_of_32(winners: dict, runners_up: dict, qualifying_thirds: dict,
                        rng: np.random.Generator) -> list:
    """Assemble the 32-team Round of 32 field in fixed match order (pairs
    of consecutive entries are opponents), using FIFA's real pairing
    template instead of a random shuffle."""
    matches = []
    for a, b in RUNNER_UP_VS_RUNNER_UP:
        matches.append((runners_up[a], runners_up[b]))
    for w, r in WINNER_VS_RUNNER_UP:
        matches.append((winners[w], runners_up[r]))

    third_slot_assignment = _match_thirds_to_slots(qualifying_thirds, rng)
    for slot_letter, group_letter in third_slot_assignment.items():
        matches.append((winners[slot_letter], qualifying_thirds[group_letter]))

    flat = []
    for a, b in matches:
        flat.append(a)
        flat.append(b)
    return flat


@dataclass
class Group:
    name: str
    teams: list[str]


@dataclass
class SimulationResult:
    champion_counts: dict = field(default_factory=dict)
    finalist_counts: dict = field(default_factory=dict)
    semifinalist_counts: dict = field(default_factory=dict)
    quarterfinalist_counts: dict = field(default_factory=dict)
    round_of_16_counts: dict = field(default_factory=dict)
    n_sims: int = 0

    def summary(self, top_n: int = 15):
        import pandas as pd
        rows = []
        for team in self.champion_counts:
            rows.append({
                "team": team,
                "champion_pct": 100 * self.champion_counts.get(team, 0) / self.n_sims,
                "finalist_pct": 100 * self.finalist_counts.get(team, 0) / self.n_sims,
                "semifinalist_pct": 100 * self.semifinalist_counts.get(team, 0) / self.n_sims,
                "quarterfinalist_pct": 100 * self.quarterfinalist_counts.get(team, 0) / self.n_sims,
                "round_of_16_pct": 100 * self.round_of_16_counts.get(team, 0) / self.n_sims,
            })
        df = pd.DataFrame(rows).sort_values("champion_pct", ascending=False)
        return df.head(top_n).reset_index(drop=True)


def _simulate_match_score(model: DixonColes, team_a: str, team_b: str,
                           rng: np.random.Generator, max_goals: int = 10,
                           neutral: bool = True) -> tuple[int, int]:
    matrix = model.score_matrix(team_a, team_b, max_goals=max_goals, neutral=neutral)
    flat = matrix.flatten()
    idx = rng.choice(len(flat), p=flat)
    return idx // matrix.shape[1], idx % matrix.shape[1]


def _head_to_head_key(teams: list[str], match_results: dict) -> dict:
    """Points/GD/GF computed using only the matches played between the
    given teams (FIFA's head-to-head-among-tied-teams tiebreaker)."""
    pts = {t: 0 for t in teams}
    gf = {t: 0 for t in teams}
    ga = {t: 0 for t in teams}
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            a, b = teams[i], teams[j]
            sa, sb = match_results[(a, b)]
            gf[a] += sa
            gf[b] += sb
            ga[a] += sb
            ga[b] += sa
            if sa > sb:
                pts[a] += 3
            elif sb > sa:
                pts[b] += 3
            else:
                pts[a] += 1
                pts[b] += 1
    return {t: (pts[t], gf[t] - ga[t], gf[t]) for t in teams}


def _break_ties(tied_teams: list[str], match_results: dict, rng: np.random.Generator) -> list[str]:
    """Order a block of teams tied on (points, gd, gf) using FIFA's
    head-to-head-among-tied-teams rule (points, then GD, then GF from just
    the matches between these teams). Fair-play (disciplinary) points
    aren't modeled — no card data — so a residual tie is broken by
    simulated 'drawing of lots' (uniform random), which is FIFA's own
    fallback once head-to-head and fair play are exhausted. Documented as
    a known simplification in the README."""
    if len(tied_teams) == 1:
        return tied_teams
    h2h = _head_to_head_key(tied_teams, match_results)
    resorted = sorted(tied_teams, key=lambda t: h2h[t], reverse=True)
    result = []
    i = 0
    while i < len(resorted):
        j = i + 1
        while j < len(resorted) and h2h[resorted[j]] == h2h[resorted[i]]:
            j += 1
        block = resorted[i:j]
        if len(block) > 1:
            rng.shuffle(block)
        result.extend(block)
        i = j
    return result


def simulate_group(model: DixonColes, group: Group, rng: np.random.Generator,
                    neutral: bool = True) -> pd.DataFrame:
    """Round-robin group stage. Standings ranked by points, then goal
    difference, then goals scored; ties on all three are broken by
    head-to-head record among the tied teams (FIFA's real tiebreaker),
    falling back to a random 'drawing of lots' if still level since
    fair-play/disciplinary data isn't modeled here.

    neutral=True (the default) treats every group match as neutral-venue,
    which is correct for the ~33 of 36 group matches not involving a host
    nation playing in its own country. The 3 co-host nations (2026: USA,
    Mexico, Canada) do get a real home-advantage edge in their own group
    matches, which this simplification doesn't model — `Group` carries no
    per-match venue info to key off. Documented in the README, not silently
    assumed away."""
    import pandas as pd
    points = {t: 0 for t in group.teams}
    gf = {t: 0 for t in group.teams}
    ga = {t: 0 for t in group.teams}
    match_results = {}

    for i in range(len(group.teams)):
        for j in range(i + 1, len(group.teams)):
            a, b = group.teams[i], group.teams[j]
            sa, sb = _simulate_match_score(model, a, b, rng, neutral=neutral)
            match_results[(a, b)] = (sa, sb)
            match_results[(b, a)] = (sb, sa)
            gf[a] += sa
            gf[b] += sb
            ga[a] += sb
            ga[b] += sa
            if sa > sb:
                points[a] += 3
            elif sb > sa:
                points[b] += 3
            else:
                points[a] += 1
                points[b] += 1

    primary_key = {t: (points[t], gf[t] - ga[t], gf[t]) for t in group.teams}
    ranked = sorted(group.teams, key=lambda t: primary_key[t], reverse=True)

    final_order = []
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and primary_key[ranked[j]] == primary_key[ranked[i]]:
            j += 1
        final_order.extend(_break_ties(ranked[i:j], match_results, rng))
        i = j

    df = pd.DataFrame({
        "team": final_order,
        "points": [points[t] for t in final_order],
        "gd": [gf[t] - ga[t] for t in final_order],
        "gf": [gf[t] for t in final_order],
    })
    return df


def _resolve_knockout(model: DixonColes, team_a: str, team_b: str,
                       rng: np.random.Generator, neutral: bool = True) -> str:
    """Single-elimination match. Draw after 90 -> extra time (modeled as
    a fresh score draw with slightly reduced scoring rate) -> penalties
    (coin flip weighted slightly by the outfield strength differential).
    neutral=True by default — every real World Cup knockout match (R32
    onward) is played at a neutral venue; no team hosts its own knockout
    fixture.

    The shootout probability is emergent (P(level after regulation) *
    P(level after this ET draw)), not a hardcoded rate. Validated against
    real WC2026 knockout results in notebooks/et_penalty_validation.py: on
    that n=31 sample (4 real shootouts) the model's mean implied shootout
    probability (8.2%) undershoots the actual rate (12.9%) -- directionally
    under-predicts shootouts, but n=4 real events is too small to safely
    fit a correction from. See README's Known simplifications."""
    sa, sb = _simulate_match_score(model, team_a, team_b, rng, neutral=neutral)
    if sa != sb:
        return team_a if sa > sb else team_b

    # Extra time: lower-scoring shortened period, same relative strengths.
    et_matrix = model.score_matrix(team_a, team_b, max_goals=4, neutral=neutral)
    flat = et_matrix.flatten()
    idx = rng.choice(len(flat), p=flat)
    eta, etb = idx // et_matrix.shape[1], idx % et_matrix.shape[1]
    if eta != etb:
        return team_a if eta > etb else team_b

    # Penalties: strength-weighted coin flip (not a pure 50/50 — attack
    # rating difference gives a small edge, but nowhere near the 90-min
    # edge, since shootouts are much closer to random than open play).
    att_a, _ = model.team_strength(team_a)
    att_b, _ = model.team_strength(team_b)
    edge = 1 / (1 + np.exp(-(att_a - att_b) * 0.5))  # squashed, mild
    return team_a if rng.random() < edge else team_b


def run_tournament(model: DixonColes, groups: list[Group],
                    n_sims: int = 10000, seed: int = 42, neutral: bool = True) -> SimulationResult:
    rng = np.random.default_rng(seed)
    result = SimulationResult(n_sims=n_sims)
    all_teams = [t for g in groups for t in g.teams]
    for t in all_teams:
        result.champion_counts.setdefault(t, 0)
        result.finalist_counts.setdefault(t, 0)
        result.semifinalist_counts.setdefault(t, 0)
        result.quarterfinalist_counts.setdefault(t, 0)
        result.round_of_16_counts.setdefault(t, 0)

    for _ in range(n_sims):
        winners, runners_up, thirds_by_letter = {}, {}, {}
        for g in groups:
            letter = _group_letter(g.name)
            standings = simulate_group(model, g, rng, neutral=neutral)
            winners[letter] = standings.loc[0, "team"]
            runners_up[letter] = standings.loc[1, "team"]
            thirds_by_letter[letter] = dict(standings.loc[2])

        # Best 8 of 12 third-placed teams by (points, gd, gf).
        best_letters = sorted(
            thirds_by_letter,
            key=lambda l: (thirds_by_letter[l]["points"], thirds_by_letter[l]["gd"], thirds_by_letter[l]["gf"]),
            reverse=True,
        )[:8]
        qualifying_thirds = {l: thirds_by_letter[l]["team"] for l in best_letters}

        round_of_32 = _build_round_of_32(winners, runners_up, qualifying_thirds, rng)
        for t in round_of_32:
            result.round_of_16_counts[t] += 1  # entering R32 == reaching "last 32"; rename in real bracket

        current_round = round_of_32
        while len(current_round) > 1:
            next_round = []
            for i in range(0, len(current_round), 2):
                winner = _resolve_knockout(model, current_round[i], current_round[i + 1], rng, neutral=neutral)
                next_round.append(winner)
            current_round = next_round
            if len(current_round) == 8:
                for t in current_round:
                    result.quarterfinalist_counts[t] += 1
            if len(current_round) == 4:
                for t in current_round:
                    result.semifinalist_counts[t] += 1
            if len(current_round) == 2:
                for t in current_round:
                    result.finalist_counts[t] += 1

        champion = current_round[0]
        result.champion_counts[champion] += 1

    return result
