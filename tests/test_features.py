"""Pre-match features (form, Elo, Dixon-Coles, odds, rolling style) on a synthetic league.

The most important property is tested for every feature group: changing the result and
statistics of a match, and of everything played on or after its date, must not change that
match's features (no information from after kickoff). src/check_leakage.py runs the same idea
on the real data; these tests make sure it also holds on data the code has never seen.
"""
import unittest

import numpy as np
import pandas as pd

from helpers import same_values, scramble_from, synthetic_matches
from feature_utils import add_match, get_match_result, get_team_stats
from match_table import FORM_COLS, form_features, market_probabilities
from ratings import DixonColes, dixon_coles_features, elo_features, season_of
from style_vectors import RAW_COLS, rolling_style


def history(results):
    h = []
    for r in results:
        gf, ga = {"W": (2, 0), "D": (1, 1), "L": (0, 1)}[r]
        add_match(h, r, gf, ga, shots=10, is_home=True)
    return h


class FormHelpers(unittest.TestCase):
    def test_points_win_rate_and_streak(self):
        s = get_team_stats(history("WWDLW"))           # oldest -> newest
        self.assertEqual(s["last5_points"], 10)
        self.assertAlmostEqual(s["win_rate"], 0.6)
        self.assertEqual(s["streak"], 1)                # the loss before the last win ends the streak
        self.assertEqual(get_team_stats(history("DLLL"))["streak"], -3)
        self.assertEqual(get_team_stats(history("WWWD"))["streak"], 0)   # a draw ends any streak

    def test_only_the_last_window_counts(self):
        # five losses long ago do not matter once five newer matches exist
        self.assertEqual(get_team_stats(history("LLLLLWWWWW"))["last5_points"], 15)

    def test_result_from_both_sides(self):
        self.assertEqual(get_match_result({"FTR": "H"}), ("W", "L"))
        self.assertEqual(get_match_result({"FTR": "A"}), ("L", "W"))
        self.assertEqual(get_match_result({"FTR": "D"}), ("D", "D"))


class SeasonOf(unittest.TestCase):
    def test_season_starts_in_july(self):
        self.assertEqual(season_of("2023-08-12"), 2023)
        self.assertEqual(season_of("2024-05-19"), 2023)
        self.assertEqual(season_of("2024-07-01"), 2024)


class NoLeakage(unittest.TestCase):
    """Future-perturbation test for every feature group, on a few matches of each season."""

    @classmethod
    def setUpClass(cls):
        cls.m = synthetic_matches()
        # one match early in a season, one mid-season and one late, in each of the later seasons
        cls.sample = [i for s in (2021, 2022, 2023) for i in
                      cls.m.index[cls.m["Season"] == s][[3, 25, 50]]]

    def check(self, fn, ids=None):
        ids = self.sample if ids is None else ids
        base = fn(self.m, ids)
        for mid in ids:
            pert = fn(scramble_from(self.m, mid), [mid])
            self.assertTrue(same_values(base.loc[mid], pert.loc[mid]), f"features of match {mid} leak")

    def test_form_features(self):
        self.check(lambda m, ids: form_features(m))

    def test_elo(self):
        self.check(lambda m, ids: elo_features(m))

    def test_rolling_style(self):
        self.check(lambda m, ids: rolling_style(m))

    def test_dixon_coles(self):
        ids = [i for i in self.sample if self.m.loc[i, "Season"] >= 2023]   # enough history to fit
        self.check(lambda m, t: dixon_coles_features(m, target_index=t), ids)

    def test_the_test_can_fail(self):
        """Canary: a feature built from the match's own result must be caught."""
        leaky = lambda m, ids: pd.DataFrame({"gd": m["FTHG"] - m["FTAG"]}, index=m.index)
        with self.assertRaises(AssertionError):
            self.check(leaky)


class Elo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = synthetic_matches(seasons=(2020, 2021))
        cls.elo = elo_features(cls.m, k=20, home_advantage=60, season_regression=0.2)

    def test_everyone_starts_level(self):
        first = self.elo.iloc[0]
        self.assertEqual(first["elo_home"], 1500.0)
        self.assertEqual(first["elo_away"], 1500.0)
        self.assertEqual(first["elo_diff"], 60.0)        # only the home advantage
        self.assertAlmostEqual(first["elo_home_win_exp"], 1 / (1 + 10 ** (-60 / 400)))

    def test_a_win_raises_the_rating(self):
        m, elo = self.m, self.elo
        for mid in m.index[:40]:
            if m.loc[mid, "FTR"] != "H":
                continue
            team, season = m.loc[mid, "HomeTeam"], m.loc[mid, "Season"]
            later = m[(m.index > mid) & (m["Season"] == season)
                      & ((m["HomeTeam"] == team) | (m["AwayTeam"] == team))]
            if later.empty:
                continue
            nxt = later.index[0]
            after = elo.loc[nxt, "elo_home" if m.loc[nxt, "HomeTeam"] == team else "elo_away"]
            self.assertGreater(after, elo.loc[mid, "elo_home"])
            return
        self.skipTest("no suitable home win in the synthetic data")


class DixonColesModel(unittest.TestCase):
    def test_probabilities_are_valid_and_home_advantage_is_learned(self):
        m = synthetic_matches(seasons=(2020, 2021, 2022))   # home teams score more on average
        model = DixonColes(half_life_days=240, l2_penalty=0.01, max_goals=10).fit(m, m["Date"].max())
        out = model.predict(["Arsenal", "Chelsea"], ["Chelsea", "Arsenal"])
        self.assertTrue(np.allclose(out[:, :3].sum(axis=1), 1.0))
        self.assertTrue((out[:, :3] > 0).all() and (out[:, 3:] > 0).all())
        self.assertGreater(model.glm.coef_[-1], 0)          # positive home-advantage coefficient
        self.assertLessEqual(abs(model.rho), 0.2)

    def test_no_forecast_without_enough_history(self):
        m = synthetic_matches(seasons=(2020,))
        feats = dixon_coles_features(m, target_index=m.index[:3])
        self.assertTrue(feats.loc[m.index[:3]].isna().all().all())


class MarketAndWarmUp(unittest.TestCase):
    def test_market_probabilities_remove_the_margin(self):
        m = synthetic_matches(seasons=(2020,))
        p = market_probabilities(m)
        for label in ("market_open", "market_close"):
            cols = [f"{label}_{o}" for o in ("home", "draw", "away")]
            self.assertTrue(np.allclose(p[cols].sum(axis=1), 1.0))
        shortest = m[["AvgH", "AvgD", "AvgA"]].to_numpy().argmin(axis=1)
        self.assertTrue((p[[f"market_open_{o}" for o in ("home", "draw", "away")]].to_numpy().argmax(axis=1)
                         == shortest).all())

    def test_warm_up_rows_are_empty(self):
        m = synthetic_matches(seasons=(2020,))
        f, s = form_features(m), rolling_style(m)
        self.assertTrue(f.iloc[:4][FORM_COLS].isna().all().all())     # nobody has 5 matches yet
        self.assertTrue(s.iloc[:4][RAW_COLS].isna().all().all())
        self.assertTrue(f.iloc[-1][FORM_COLS].notna().all())


if __name__ == "__main__":
    unittest.main()
