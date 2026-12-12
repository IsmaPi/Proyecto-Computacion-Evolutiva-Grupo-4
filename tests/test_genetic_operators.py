import unittest

import numpy as np

from lunar_evo.algorithms.ga_weights import offspring
from lunar_evo.operators import rank_selection


class RankSelectionTests(unittest.TestCase):
    def test_selects_distinct_valid_parents(self):
        selected = rank_selection(
            [1.0, 3.0, 2.0, 4.0],
            np.random.default_rng(42),
            n=3,
        )

        self.assertEqual(len(selected), 3)
        self.assertEqual(len(set(selected)), 3)
        self.assertTrue(np.all((0 <= selected) & (selected < 4)))

    def test_favors_higher_fitness_without_using_fitness_scale(self):
        rng = np.random.default_rng(7)
        counts = np.zeros(4, dtype=int)
        fitness = [-1000.0, -10.0, 2.0, 100000.0]

        for _ in range(5000):
            selected = rank_selection(fitness, rng)
            counts[selected[0]] += 1

        self.assertGreater(counts[3], counts[0])

    def test_rejects_non_finite_fitness(self):
        with self.assertRaisesRegex(ValueError, "vector finito"):
            rank_selection([1.0, np.inf], np.random.default_rng(0))

    def test_rank_selection_and_blx_work_together_for_offspring(self):
        population = [
            np.array([float(index), -float(index)])
            for index in range(4)
        ]
        cfg = {
            "selection": "rank",
            "crossover": "blx",
            "p_crossover": 1.0,
            "blx_alpha": 0.5,
            "weight_clip": 5.0,
            "tournament_k": 2,
        }

        children = offspring(
            population,
            np.array([1.0, 2.0, 3.0, 4.0]),
            cfg,
            np.random.default_rng(5),
        )

        self.assertEqual(len(children), 2)
        self.assertEqual(children[0].shape, (2,))
        self.assertEqual(children[1].shape, (2,))
        self.assertTrue(np.isfinite(children).all())


if __name__ == "__main__":
    unittest.main()
