import unittest

import numpy as np

from lunar_evo.supervised import (
    rank_episode_weights,
    train_behavior_cloning,
)


class SupervisedTrainingTests(unittest.TestCase):
    def test_training_reduces_loss_and_splits_by_episode(self):
        rng = np.random.default_rng(7)
        observations = np.zeros((400, 8), dtype=np.float64)
        observations[:, 0] = rng.uniform(-1.0, 1.0, size=400)
        actions = np.where(observations[:, 0] > 0, 2, 0)
        episode_ids = np.arange(400) % 4
        rewards = np.choose(episode_ids, [-20.0, 0.0, 20.0, 40.0])

        _, report = train_behavior_cloning(
            observations,
            actions,
            episode_ids,
            [[8, "tanh"]],
            np.random.default_rng(12),
            epochs=60,
            batch_size=32,
            learning_rate=0.01,
            validation_fraction=0.25,
            rewards=rewards,
        )

        self.assertLess(
            report["history"][-1]["train_loss"],
            report["history"][0]["train_loss"],
        )
        self.assertTrue(
            set(report["training_episodes"]).isdisjoint(
                report["validation_episodes"]
            )
        )
        self.assertEqual(report["episode_weighting"], "return_rank")
        self.assertTrue(report["training_episode_weights"])
        weighted_episodes = report["training_episode_weights"]
        lowest = min(weighted_episodes, key=lambda item: item["return"])
        highest = max(weighted_episodes, key=lambda item: item["return"])
        self.assertLess(lowest["weight"], highest["weight"])

    def test_return_ranking_assigns_more_weight_to_better_episodes(self):
        weights = rank_episode_weights([-10.0, 0.0, 30.0])
        np.testing.assert_allclose(weights, [0.5, 1.75, 3.0])

    def test_requires_multiple_episodes(self):
        observations = np.zeros((8, 8))
        actions = np.zeros(8, dtype=np.int64)
        episode_ids = np.zeros(8, dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "al menos dos episodios"):
            train_behavior_cloning(
                observations,
                actions,
                episode_ids,
                [[4, "tanh"]],
                np.random.default_rng(1),
            )


if __name__ == "__main__":
    unittest.main()
