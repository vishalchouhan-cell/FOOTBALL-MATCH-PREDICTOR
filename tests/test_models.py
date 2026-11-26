"""The team-news adjustment (evaluate_news.NewsShift) and the exported final model
(explain_model.FinalModel): exactness of the SHAP values and agreement with scikit-learn."""
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import helpers  # noqa: F401  (puts src/ on the path)
import evaluate_news as E
from explain_model import FinalModel


def base_forecasts(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([4, 2.5, 3], size=n)
    return np.log(p), p


class NewsShiftModel(unittest.TestCase):
    def test_without_features_the_base_forecast_is_returned(self):
        logp, p = base_forecasts(50)
        model = E.NewsShift().fit(logp, np.empty((50, 0)), np.zeros(50, dtype=int))
        self.assertTrue(np.allclose(model.predict_proba(logp, np.empty((50, 0))), p))

    def test_shift_moves_only_the_home_away_balance(self):
        logp, p = base_forecasts(5)
        s = np.array([0.3, -0.2, 0.0, 1.0, -1.0])
        q = np.exp(E.NewsShift._logq(logp, s))
        self.assertTrue(np.allclose(q.sum(axis=1), 1.0))
        # home/away odds ratio is multiplied by exp(2s); home/draw by exp(s)
        self.assertTrue(np.allclose(np.log(q[:, 0] / q[:, 2]) - np.log(p[:, 0] / p[:, 2]), 2 * s))
        self.assertTrue(np.allclose(np.log(q[:, 0] / q[:, 1]) - np.log(p[:, 0] / p[:, 1]), s))

    def test_learns_the_direction_of_a_real_signal(self):
        """Simulate matches where the away side missing players really helps the home side."""
        rng = np.random.default_rng(1)
        n = 3000
        logp, _ = base_forecasts(n, seed=2)
        gap = rng.normal(0, 1, n)                    # away minus home absences
        true = np.exp(E.NewsShift._logq(logp, 0.4 * gap))
        y = np.array([rng.choice(3, p=row) for row in true])
        model = E.NewsShift(lam=1.0).fit(logp, gap[:, None], y)
        self.assertGreater(model.effect_per_unit[0], 0.2)
        self.assertLess(model.effect_per_unit[0], 0.6)

    def test_strong_penalty_shrinks_to_no_effect(self):
        rng = np.random.default_rng(3)
        logp, _ = base_forecasts(200)
        model = E.NewsShift(lam=1e9).fit(logp, rng.normal(size=(200, 2)), rng.integers(0, 3, 200))
        self.assertTrue(np.allclose(model.beta, 0.0, atol=1e-6))


class ExportedFinalModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.X = rng.normal(size=(400, 4)) * [1, 5, 0.1, 2] + [0, 10, 0, -3]
        logits = cls.X @ np.array([[0.8, 0.0, -0.8], [0.1, 0, -0.1], [2, 0, -2], [0, 0.2, 0]])
        cls.y = np.array([rng.choice(3, p=np.exp(l) / np.exp(l).sum()) for l in logits])
        cls.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(cls.X, cls.y)
        cls.model = FinalModel.from_sklearn(cls.pipe, ["a", "b", "c", "d"],
                                            extra={"news": {"effect_per_unit": 0.25}})

    def test_same_probabilities_as_scikit_learn(self):
        self.assertTrue(np.allclose(self.model.predict(self.X), self.pipe.predict_proba(self.X), atol=1e-9))

    def test_shap_values_add_up_exactly(self):
        x = self.X[:1]
        ex = self.model.explain(x)
        p = self.model.predict(x)[0]
        total = ex["baseline"] + ex["features"]["contribution"].sum()
        self.assertAlmostEqual(total, np.log(p[0] / p[2]), places=9)

    def test_news_term_is_part_of_the_explanation(self):
        x = self.X[:1]
        ex = self.model.explain(x, ais_gap=2.0)
        p = self.model.predict(x, ais_gap=2.0)[0]
        total = ex["baseline"] + sum(ex["groups"].values())
        self.assertAlmostEqual(total, np.log(p[0] / p[2]), places=9)
        self.assertAlmostEqual(ex["groups"]["Team news (absences)"], 2 * 0.25 * 2.0)

    def test_away_absences_raise_the_home_win_probability(self):
        x = self.X[:1]
        self.assertGreater(self.model.predict(x, ais_gap=2.0)[0, 0], self.model.predict(x)[0, 0])
        self.assertLess(self.model.predict(x, ais_gap=-2.0)[0, 0], self.model.predict(x)[0, 0])

    def test_save_and_load_round_trip(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            self.model.save(path)
            again = FinalModel.load(path)
        self.assertTrue(np.allclose(again.predict(self.X[:10], 1.0), self.model.predict(self.X[:10], 1.0)))


if __name__ == "__main__":
    unittest.main()
