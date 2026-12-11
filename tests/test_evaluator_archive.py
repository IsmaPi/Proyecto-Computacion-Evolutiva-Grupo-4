import unittest
from unittest.mock import patch

import numpy as np

from lunar_evo.evaluation.evaluator import Evaluator
from lunar_evo.network import n_params


class DummyEnv:
    def close(self):
        pass


class EvaluatorArchiveTests(unittest.TestCase):
    def test_keeps_top_five_unique_candidates_in_fitness_order(self):
        hidden = [[2, "tanh"]]
        cfg = {
            "hidden": hidden,
            "n_scenarios": 1,
            "budget_episodes": 10,
            "enable_wind": False,
            "max_episode_steps": 100,
        }
        returns = iter((1, 8, 3, 10, 4, 7, 2))
        candidates = [
            np.full(n_params(hidden), value, dtype=np.float64)
            for value in range(6)
        ]
        evaluated = candidates + [candidates[1]]

        with (
            patch(
                "lunar_evo.evaluation.evaluator.make_env",
                return_value=DummyEnv(),
            ),
            patch(
                "lunar_evo.evaluation.evaluator.run_episode",
                side_effect=lambda *args: (next(returns), 1),
            ),
        ):
            with Evaluator(cfg) as evaluator:
                for candidate in evaluated:
                    evaluator.evaluate(candidate)
                result = evaluator.result()

        archived = result["top_candidates"]
        self.assertEqual(len(archived), 5)
        self.assertEqual(
            [entry["fitness"] for entry in archived],
            [10.0, 8.0, 7.0, 4.0, 3.0],
        )
        self.assertTrue(
            all(len(entry["weights"]) == n_params(hidden) for entry in archived)
        )


if __name__ == "__main__":
    unittest.main()
