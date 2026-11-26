"""Strength ratings used as baselines and as features: Elo and a Dixon-Coles goals model.

Both are computed strictly from matches played BEFORE the match being rated:
- Elo ratings are updated one match at a time, in date order; each match gets the
  ratings as they stood before kickoff.
- The Dixon-Coles model is refitted once per match day, on all earlier match days only.
check_leakage.py tests both properties automatically.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

from config import CFG

ELO_CFG = CFG["ratings"]["elo"]
DC_CFG = CFG["ratings"]["dixon_coles"]


def season_of(date):
    """Season start year: matches from July onwards belong to the season starting that year."""
    date = pd.Timestamp(date)
    return date.year if date.month >= 7 else date.year - 1


# -------------------------------------------------------------------------
# Elo
# -------------------------------------------------------------------------

def _goal_diff_multiplier(goal_diff):
    """World Football Elo margin-of-victory multiplier."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def elo_features(matches, k=None, home_advantage=None, season_regression=None, base=1500.0):
    """Pre-match Elo ratings for every match.

    matches: DataFrame sorted by Date with HomeTeam, AwayTeam, FTHG, FTAG, Season.
    Returns a DataFrame (same index) with elo_home, elo_away, elo_diff, elo_home_win_exp.

    Season handling: at the start of each season every rating is pulled part of the way
    back to the league mean, and newly promoted teams start at the average final rating
    of the teams relegated the season before (the fixture list, i.e. who is in the
    league, is known before a season starts, so this uses no future results).
    """
    k = ELO_CFG["k"] if k is None else k
    home_advantage = ELO_CFG["home_advantage"] if home_advantage is None else home_advantage
    season_regression = ELO_CFG["season_regression"] if season_regression is None else season_regression

    ratings = {}
    teams_by_season = {
        s: set(g["HomeTeam"]) | set(g["AwayTeam"]) for s, g in matches.groupby("Season")
    }
    seasons = sorted(teams_by_season)
    out = np.zeros((len(matches), 3))
    current_season = None

    for i, (_, row) in enumerate(matches.iterrows()):
        season = row["Season"]
        if season != current_season:
            prev_idx = seasons.index(season) - 1
            if current_season is None or prev_idx < 0:
                for t in teams_by_season[season]:
                    ratings.setdefault(t, base)
            else:
                prev_teams = teams_by_season[seasons[prev_idx]]
                now_teams = teams_by_season[season]
                relegated = prev_teams - now_teams
                promoted_start = (np.mean([ratings[t] for t in relegated])
                                  if relegated else base - 100.0)
                league_mean = np.mean([ratings[t] for t in prev_teams])
                for t in list(ratings):
                    ratings[t] = league_mean + (1 - season_regression) * (ratings[t] - league_mean)
                for t in now_teams - prev_teams:
                    ratings[t] = promoted_start
            current_season = season

        home, away = row["HomeTeam"], row["AwayTeam"]
        r_h, r_a = ratings[home], ratings[away]
        exp_home = 1.0 / (1.0 + 10 ** (-(r_h + home_advantage - r_a) / 400.0))
        out[i] = (r_h, r_a, exp_home)

        # update after the match (this match's result never affects its own features)
        gd = row["FTHG"] - row["FTAG"]
        score = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
        delta = k * _goal_diff_multiplier(gd) * (score - exp_home)
        ratings[home] = r_h + delta
        ratings[away] = r_a - delta

    feats = pd.DataFrame(out, index=matches.index, columns=["elo_home", "elo_away", "elo_home_win_exp"])
    feats["elo_diff"] = feats["elo_home"] + home_advantage - feats["elo_away"]
    return feats[["elo_home", "elo_away", "elo_diff", "elo_home_win_exp"]]


# -------------------------------------------------------------------------
# Dixon-Coles (time-weighted Poisson goals model with low-score correction)
# -------------------------------------------------------------------------

def _dc_tau(x, y, lam, mu, rho):
    """Dixon-Coles adjustment for the 0-0, 1-0, 0-1 and 1-1 scorelines."""
    tau = np.ones_like(lam)
    tau = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, tau)
    tau = np.where((x == 0) & (y == 1), 1 + lam * rho, tau)
    tau = np.where((x == 1) & (y == 0), 1 + mu * rho, tau)
    tau = np.where((x == 1) & (y == 1), 1 - rho, tau)
    return tau


class DixonColes:
    """Two-step Dixon-Coles fit.

    Step 1: weighted Poisson regression, log(goals) = attack[team] + defence[opponent] + home.
    Step 2: the low-score correlation rho, by maximum likelihood with step-1 rates fixed.
    Older matches get exponentially smaller weights (half-life in config.yaml).
    """

    def __init__(self, half_life_days=None, l2_penalty=None, max_goals=None):
        self.half_life_days = DC_CFG["half_life_days"] if half_life_days is None else half_life_days
        self.l2_penalty = DC_CFG["l2_penalty"] if l2_penalty is None else l2_penalty
        self.max_goals = DC_CFG["max_goals"] if max_goals is None else max_goals

    def _design(self, attackers, defenders, is_home):
        n = len(attackers)
        X = np.zeros((n, 2 * self.n_teams + 1))
        for i, (a, d) in enumerate(zip(attackers, defenders)):
            if a in self.team_idx:
                X[i, self.team_idx[a]] = 1.0
            if d in self.team_idx:
                X[i, self.n_teams + self.team_idx[d]] = 1.0
        X[:, -1] = is_home
        return X

    def fit(self, history, ref_date):
        """history: matches played before ref_date (HomeTeam, AwayTeam, FTHG, FTAG, Date)."""
        teams = sorted(set(history["HomeTeam"]) | set(history["AwayTeam"]))
        self.team_idx = {t: i for i, t in enumerate(teams)}
        self.n_teams = len(teams)

        age_days = (pd.Timestamp(ref_date) - history["Date"]).dt.days.to_numpy()
        w = 0.5 ** (age_days / self.half_life_days)

        X = np.vstack([
            self._design(history["HomeTeam"], history["AwayTeam"], 1.0),
            self._design(history["AwayTeam"], history["HomeTeam"], 0.0),
        ])
        y = np.concatenate([history["FTHG"].to_numpy(), history["FTAG"].to_numpy()])
        self.glm = PoissonRegressor(alpha=self.l2_penalty, max_iter=1000)
        self.glm.fit(X, y, sample_weight=np.concatenate([w, w]))

        lam, mu = self._rates(history["HomeTeam"], history["AwayTeam"])
        hg, ag = history["FTHG"].to_numpy(), history["FTAG"].to_numpy()

        def neg_ll(rho):
            tau = _dc_tau(hg, ag, lam, mu, rho)
            if np.any(tau <= 0):
                return np.inf
            return -np.sum(w * np.log(tau))

        self.rho = minimize_scalar(neg_ll, bounds=(-0.2, 0.2), method="bounded").x
        return self

    def _rates(self, home_teams, away_teams):
        lam = self.glm.predict(self._design(home_teams, away_teams, 1.0))
        mu = self.glm.predict(self._design(away_teams, home_teams, 0.0))
        return lam, mu

    def predict(self, home_teams, away_teams):
        """Return (p_home, p_draw, p_away, expected home goals, expected away goals) per match."""
        lam, mu = self._rates(list(home_teams), list(away_teams))
        g = np.arange(self.max_goals + 1)
        out = np.zeros((len(lam), 5))
        for i, (l, m) in enumerate(zip(lam, mu)):
            mat = np.outer(poisson.pmf(g, l), poisson.pmf(g, m))
            mat[:2, :2] *= _dc_tau(np.array([[0, 0], [1, 1]]), np.array([[0, 1], [0, 1]]),
                                   np.full((2, 2), l), np.full((2, 2), m), self.rho)
            mat /= mat.sum()
            out[i] = (np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum(), l, m)
        return out


def dixon_coles_features(matches, target_index=None, **dc_kwargs):
    """Pre-match Dixon-Coles probabilities, refitting once per match day on earlier days only.

    target_index: optional subset of row labels to compute (used by the leakage check).
    Matches with fewer than `min_history_matches` earlier matches get NaN.
    """
    cols = ["dc_home", "dc_draw", "dc_away", "dc_exp_home_goals", "dc_exp_away_goals"]
    feats = pd.DataFrame(np.nan, index=matches.index, columns=cols)
    todo = matches if target_index is None else matches.loc[target_index]
    min_hist = DC_CFG["min_history_matches"]

    for date, day in todo.groupby("Date"):
        history = matches[matches["Date"] < date]
        if len(history) < min_hist:
            continue
        model = DixonColes(**dc_kwargs).fit(history, date)
        feats.loc[day.index, cols] = model.predict(day["HomeTeam"], day["AwayTeam"])
    return feats
