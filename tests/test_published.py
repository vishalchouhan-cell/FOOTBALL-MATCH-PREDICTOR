"""The published approach and the betting-market measures (src/published_benchmarks.py).

pi-ratings are checked against a hand-worked update, for leakage (a match's ratings may only use
earlier matches) and for how a team new to the league starts. The closing-line value and the
flat-stake helper are checked on numbers small enough to work out by hand.
"""
import unittest

import numpy as np

from helpers import same_values, scramble_from, synthetic_matches
import published_benchmarks as P


class PiRatingUpdate(unittest.TestCase):
    def test_hand_worked_home_win(self):
        # from zero ratings a 2-0 home win is 2 goals better than expected: psi = 3 log10(1 + 2), so the
        # home side's home rating rises by 0.035 psi and its away rating by 0.7 of that; the away side
        # falls by the same amounts
        home, away = [0.0, 0.0], [0.0, 0.0]
        expected = P.pi_update(home, away, 2, 0)
        step = 0.035 * 3 * np.log10(3)
        self.assertEqual(expected, 0.0)
        np.testing.assert_allclose(home, [step, 0.7 * step])
        np.testing.assert_allclose(away, [-0.7 * step, -step])

    def test_worse_than_expected_lowers_the_home_side(self):
        home, away = [1.0, 0.5], [0.0, 0.0]      # the home side is expected to win by about 1.15 goals
        P.pi_update(home, away, 0, 0)
        self.assertLess(home[0], 1.0)
        self.assertLess(home[1], 0.5)
        self.assertGreater(away[1], 0.0)
        self.assertGreater(away[0], 0.0)

    def test_expected_goal_difference(self):
        self.assertAlmostEqual(P.pi_expected_gd(3.0), 9.0)        # 10^(3/3) - 1
        self.assertAlmostEqual(P.pi_expected_gd(-3.0), -9.0)
        self.assertEqual(P.pi_expected_gd(0.0), 0.0)


class PiRatingFeatures(unittest.TestCase):
    def test_no_information_from_after_kickoff(self):
        m = synthetic_matches()
        base = P.pi_ratings(m)
        for match_id in (m.index[60], m.index[150], m.index[-5]):
            scrambled = P.pi_ratings(scramble_from(m, match_id))
            self.assertTrue(same_values(base.loc[:match_id], scrambled.loc[:match_id]),
                            f"pi-ratings of match {match_id} or earlier changed")
            self.assertFalse(same_values(base, scrambled))       # later matches do change

    def test_first_match_starts_from_zero(self):
        f = P.pi_ratings(synthetic_matches())
        np.testing.assert_allclose(f.iloc[0].to_numpy(), 0.0)

    def test_new_team_takes_over_the_ratings_of_the_team_it_replaces(self):
        m = synthetic_matches(seasons=(2020, 2021))
        renamed = m.copy()
        second = renamed["Season"] == 2021
        for col in ("HomeTeam", "AwayTeam"):
            renamed.loc[second, col] = renamed.loc[second, col].replace("Burnley", "Sunderland")
        # Burnley leaves, Sunderland joins: Sunderland starts where Burnley ended, so nothing changes
        self.assertTrue(same_values(P.pi_ratings(m), P.pi_ratings(renamed)))


class MarketMeasures(unittest.TestCase):
    def test_closing_line_value(self):
        self.assertAlmostEqual(P.closing_line_value(0.40, 0.44), 0.10)   # the price shortened: +10%
        self.assertAlmostEqual(P.closing_line_value(0.50, 0.45), -0.10)

    def test_flat_bets(self):
        mean, lo, hi = P.flat_bets(np.array([True, False]), np.array([3.0, 2.0]))
        self.assertAlmostEqual(mean, 0.5)                                # +2 and -1 over two bets
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)


if __name__ == "__main__":
    unittest.main()
