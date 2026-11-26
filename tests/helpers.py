"""Shared helpers for the tests: puts src/ on the import path and builds small synthetic leagues.

The synthetic league has the same columns as a football-data.co.uk season file, so the real
feature code runs on it unchanged, but it is small enough for the tests to run in seconds and
needs no downloaded data.
"""
import itertools
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")   # never open a plot window during tests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

TEAMS = ["Arsenal", "Brentford", "Chelsea", "Everton", "Fulham", "Leeds", "Wolves", "Burnley"]
STAT_COLS = ["HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]


def round_robin(teams):
    """Double round robin by the circle method: list of rounds, each a list of (home, away)."""
    teams = list(teams)
    n = len(teams)
    rounds = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        rounds.append([(h, a) if r % 2 == 0 else (a, h) for h, a in pairs])
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(a, h) for h, a in rnd] for rnd in rounds]


def synthetic_matches(seasons=(2020, 2021, 2022, 2023), teams=TEAMS, seed=0):
    """A sorted match DataFrame (index 'match_id') with results, in-match stats, odds and Season."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in seasons:
        day = pd.Timestamp(f"{season}-08-15")
        for rnd in round_robin(teams):
            for home, away in rnd:
                hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.1))
                row = {"Div": "E0", "Date": day, "Time": "15:00", "HomeTeam": home, "AwayTeam": away,
                       "FTHG": hg, "FTAG": ag, "FTR": "H" if hg > ag else ("D" if hg == ag else "A"),
                       "Season": season}
                for c in STAT_COLS:
                    lam = 1.5 if c[-1] == "R" or c.endswith("Y") else (5 if c.endswith("ST") else 12)
                    row[c] = int(rng.poisson(lam)) if not c.endswith("R") else int(rng.random() < 0.05)
                odds = rng.uniform(1.5, 5.0, 3)
                row.update({"AvgH": odds[0], "AvgD": odds[1] + 1.0, "AvgA": odds[2],
                            "AvgCH": odds[0] * 0.98, "AvgCD": odds[1] + 1.0, "AvgCA": odds[2] * 1.02})
                rows.append(row)
            day += pd.Timedelta(days=7)
    df = pd.DataFrame(rows)
    df["target"] = df["FTR"].map({"H": 0, "D": 1, "A": 2})
    df.index.name = "match_id"
    return df


def scramble_from(matches, match_id, seed=1):
    """Copy of `matches` where the result and stats of `match_id` and of every match on or after
    its date are changed (what a leak-free feature must not notice)."""
    rng = np.random.default_rng(seed)
    out = matches.copy()
    d = matches.loc[match_id, "Date"]
    later = out["Date"] >= d
    n = int(later.sum())
    hg, ag = rng.integers(0, 7, n), rng.integers(0, 7, n)
    out.loc[later, "FTHG"], out.loc[later, "FTAG"] = hg, ag
    out.loc[later, "FTR"] = np.where(hg > ag, "H", np.where(hg == ag, "D", "A"))
    out.loc[later, "target"] = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    for c in STAT_COLS:
        out.loc[later, c] = rng.integers(0, 30, n)
    # make sure the match's own result really changes
    out.loc[match_id, ["FTHG", "FTAG"]] = [int(matches.loc[match_id, "FTHG"]) + 3, int(matches.loc[match_id, "FTAG"])]
    out.loc[match_id, "FTR"], out.loc[match_id, "target"] = "H", 0
    return out


def same_values(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return bool(np.all(np.isclose(a, b, rtol=0, atol=1e-9) | (np.isnan(a) & np.isnan(b))))


def all_pairs(teams=TEAMS):
    return list(itertools.permutations(teams, 2))
