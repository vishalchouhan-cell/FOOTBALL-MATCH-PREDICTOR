"""Builds one table with a row per match and every pre-match signal used for evaluation:

- form features      : the 16 rolling features from feature_utils.py (same values as features.csv)
- Elo ratings        : src/ratings.py
- Dixon-Coles model  : src/ratings.py
- bookmaker odds     : implied probabilities with the bookmaker margin removed
- rolling style      : src/style_vectors.py (raw metrics; strength adjustment and PCA
                       are fitted later, on training seasons only)

Output: data/processed/match_table.csv
Run:    python src/match_table.py
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from config import CFG, PROCESSED_DIR
from feature_utils import LAST_N_MATCHES, get_team_stats, get_match_result, add_match
from ratings import season_of, elo_features, dixon_coles_features
from style_vectors import rolling_style
from tactical_profiler import load_all_raw_matches

MATCH_TABLE = os.path.join(PROCESSED_DIR, "match_table.csv")
TARGET_MAP = {"H": 0, "D": 1, "A": 2}
OUTCOMES = ["home", "draw", "away"]

FORM_COLS = [
    "home_win_rate", "away_win_rate", "home_avg_goals", "away_avg_goals",
    "home_last5_points", "away_last5_points", "home_form", "away_form",
    "home_goal_difference", "away_goal_difference", "home_avg_conceded", "away_avg_conceded",
    "home_avg_shots", "away_avg_shots", "home_streak", "away_streak",
]
ELO_COLS = ["elo_home", "elo_away", "elo_diff", "elo_home_win_exp"]
DC_COLS = ["dc_home", "dc_draw", "dc_away", "dc_exp_home_goals", "dc_exp_away_goals"]


def load_matches():
    """All raw matches for the configured league, sorted by date, with Season and target."""
    df = load_all_raw_matches()
    df = df.dropna(subset=["FTR"]).reset_index(drop=True).copy()
    df["Season"] = df["Date"].map(season_of)
    df["target"] = df["FTR"].map(TARGET_MAP)
    df.index.name = "match_id"
    return df


def form_features(matches):
    """Rolling form features, computed with the shared helpers in feature_utils.py.

    Rows where either team has fewer than LAST_N_MATCHES earlier matches are NaN (warm-up).
    """
    team_history = defaultdict(list)
    out = pd.DataFrame(np.nan, index=matches.index, columns=FORM_COLS)

    for idx, row in matches.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        if len(team_history[home]) >= LAST_N_MATCHES and len(team_history[away]) >= LAST_N_MATCHES:
            h = get_team_stats(team_history[home])
            a = get_team_stats(team_history[away])
            out.loc[idx] = [
                h["win_rate"], a["win_rate"], h["avg_goals"], a["avg_goals"],
                h["last5_points"], a["last5_points"], h["home_form"], a["away_form"],
                h["goal_difference"], a["goal_difference"], h["avg_conceded"], a["avg_conceded"],
                h["avg_shots"], a["avg_shots"], h["streak"], a["streak"],
            ]
        home_result, away_result = get_match_result(row)
        add_match(team_history[home], home_result, row["FTHG"], row["FTAG"], row["HS"], True)
        add_match(team_history[away], away_result, row["FTAG"], row["FTHG"], row["AS"], False)
    return out


def market_probabilities(matches):
    """Bookmaker-implied probabilities for each odds set in config.yaml (margin removed
    by normalising the inverse odds so they sum to 1)."""
    out = {}
    for prefix, label in CFG["evaluation"]["market_odds"].items():
        cols = [f"{prefix}H", f"{prefix}D", f"{prefix}A"]
        if not all(c in matches.columns for c in cols):
            continue
        inv = 1.0 / matches[cols].to_numpy(dtype=float)
        probs = inv / inv.sum(axis=1, keepdims=True)
        for j, o in enumerate(OUTCOMES):
            out[f"{label}_{o}"] = probs[:, j]
    return pd.DataFrame(out, index=matches.index)


def build_match_table(matches=None):
    if matches is None:
        matches = load_matches()
    ident = matches[["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "target"]]
    parts = [
        ident,
        form_features(matches),
        elo_features(matches),
        dixon_coles_features(matches),
        market_probabilities(matches),
        rolling_style(matches),
    ]
    return pd.concat(parts, axis=1)


def main():
    table = build_match_table()
    table.to_csv(MATCH_TABLE)
    print(f"Saved {MATCH_TABLE}  shape={table.shape}")
    print(table.groupby("Season")[["dc_home", "elo_diff", "home_win_rate"]].count())


if __name__ == "__main__":
    main()
