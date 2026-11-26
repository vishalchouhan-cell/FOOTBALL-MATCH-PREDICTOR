"""Course benchmarks: joining tabular and sequence predictions by match (stacking), the frozen
autoencoder encoder, the promoted-team cluster fallback and the RPS used in the course tables."""
import unittest

import numpy as np
import pandas as pd
import torch

import helpers  # noqa: F401  (puts src/ on the path)
import metrics as M
from feature_engineering_tactical import promoted_team_fallback
from train_cnn_autoencoder import DenoisingAutoencoder, LatentDAEClassifier
from train_lstm_stacking import align_to_sequences, evaluate_ranked_probability_score, score_probabilities

DAY = pd.Timestamp("2024-08-17")
KEYS = [(DAY, "Arsenal", "Wolves"), (DAY, "Chelsea", "Fulham"), (DAY, "Leeds", "Everton"),
        (DAY + pd.Timedelta(days=7), "Wolves", "Leeds")]
LABELS = np.array([0, 2, 1, 0])


class StackingAlignment(unittest.TestCase):
    """The tabular rows (dataset_temporal.py) and the sequence rows (train_cnn_autoencoder.py) can list
    matches of the same day in a different order; they must be joined by match, not by position."""

    def splits_and_tensors(self, seq_order):
        splits = {"keys_test": KEYS, "y_test": LABELS}
        tensors = {"keys_test": [KEYS[i] for i in seq_order],
                   "y_test": torch.tensor(LABELS[seq_order], dtype=torch.long)}
        return splits, tensors

    def test_rows_are_matched_by_date_and_teams(self):
        seq_order = [2, 0, 1, 3]                      # same-day matches shuffled
        splits, tensors = self.splits_and_tensors(seq_order)
        order, y = align_to_sequences(splits, tensors, "test")
        self.assertEqual(list(order), seq_order)
        self.assertTrue(np.array_equal(y, LABELS[seq_order]))
        # tabular forecasts re-ordered with `order` now belong to the same match as each tensor row
        tabular_probs = np.eye(3)[LABELS]                # a "forecast" that encodes each match's result
        self.assertTrue(np.array_equal(tabular_probs[order].argmax(axis=1), y))

    def test_different_matches_are_an_error_not_a_silent_mix_up(self):
        splits, tensors = self.splits_and_tensors([0, 1, 2, 3])
        tensors["keys_test"] = tensors["keys_test"][:-1] + [(DAY, "Spurs", "Burnley")]
        with self.assertRaises(ValueError):
            align_to_sequences(splits, tensors, "test")

    def test_conflicting_results_are_an_error(self):
        splits, tensors = self.splits_and_tensors([1, 0, 2, 3])
        tensors["y_test"] = torch.tensor(LABELS, dtype=torch.long)   # labels NOT re-ordered: mismatch
        with self.assertRaises(ValueError):
            align_to_sequences(splits, tensors, "test")


class CourseMetrics(unittest.TestCase):
    def test_rps_matches_the_main_evaluation(self):
        rng = np.random.default_rng(0)
        p = rng.dirichlet([3, 2, 2], size=200)
        y = rng.integers(0, 3, 200)
        self.assertAlmostEqual(evaluate_ranked_probability_score(y, p),
                               round(float(M.rps_per_match(y, p).mean()), 4))

    def test_scores_from_probabilities(self):
        s = score_probabilities(np.array([0, 1, 2, 0]),
                                np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.5, 0.2, 0.3], [0.7, 0.2, 0.1]]))
        self.assertEqual(s["accuracy"], 0.75)
        self.assertEqual(s["draw_f1"], 1.0)
        self.assertTrue(0 < s["rps"] < 1 and s["log_loss"] > 0)


class FrozenAutoencoder(unittest.TestCase):
    def test_training_the_classifier_does_not_change_the_encoder(self):
        torch.manual_seed(0)
        dae = DenoisingAutoencoder(input_dim=25, latent_dim=4)
        dae.train()
        for _ in range(5):                               # give BatchNorm some pre-training statistics
            dae(torch.randn(64, 25))
        dae.eval()
        before = {k: v.clone() for k, v in dae.encoder.state_dict().items()}
        clf = LatentDAEClassifier(dae)
        opt = torch.optim.Adam(clf.fc.parameters(), lr=0.01)
        x, y = torch.randn(200, 25) * 3 + 1, torch.randint(0, 3, (200,))   # data unlike pre-training
        for _ in range(10):
            clf.train()
            opt.zero_grad()
            torch.nn.functional.cross_entropy(clf(x), y).backward()
            opt.step()
        self.assertFalse(clf.dae_encoder.training)       # encoder stays in eval mode
        self.assertTrue(clf.fc.training)                 # the head does train (dropout on)
        for k, v in clf.dae_encoder.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), f"encoder {k} changed")


class PromotedTeamFallback(unittest.TestCase):
    def test_uses_the_cluster_with_the_lowest_pc1_whatever_its_number(self):
        profiles = pd.DataFrame({"Cluster": [0, 0, 1, 1, 2, 2],
                                 "PC1": [-3.0, -2.0, 2.5, 3.0, 0.0, 0.2],
                                 "PC2": [1.0, 0.0, -1.0, -1.0, 0.5, 0.5]},
                                index=list("ABCDEF"))
        pc1, pc2, cluster = promoted_team_fallback(profiles)
        self.assertEqual(cluster, 0)                     # here cluster 0 is the low-block one, not 2
        self.assertAlmostEqual(pc1, -2.5)
        self.assertAlmostEqual(pc2, 0.5)


if __name__ == "__main__":
    unittest.main()
