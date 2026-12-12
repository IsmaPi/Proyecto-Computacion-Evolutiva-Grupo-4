import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lunar_evo import analysis


class FinalEvaluationTests(unittest.TestCase):
    def test_uses_reserved_seeds_for_all_models(self):
        seeds = [71, 83]
        calls = []

        def fake_episode_results(weights, cfg, scenarios):
            calls.append((cfg, list(scenarios)))
            offset = float(weights[0])
            return [(100.0 + offset, 10), (200.0 + offset, 20)]

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "policy.npz"
            np.savez(
                model_path,
                weights=np.array([5.0]),
                hidden=np.asarray(json.dumps([[1, "tanh"]])),
            )
            run = {
                "best_weights": [10.0],
                "best_hidden": [[1, "tanh"]],
                "config": {"enable_wind": True, "max_episode_steps": 500},
            }
            run_path = Path(directory) / "run.json"
            run_path.write_text(json.dumps(run), encoding="utf-8")

            with (
                patch.object(analysis, "robustness_scenarios", return_value=seeds),
                patch.object(analysis, "episode_results", fake_episode_results),
            ):
                report = analysis.final_evaluation(
                    {"npz": model_path, "json": run_path, "dict": run},
                    wind=False,
                )

        self.assertEqual(report["seeds"], seeds)
        self.assertEqual([call[1] for call in calls], [seeds] * 3)
        self.assertTrue(all(call[0]["enable_wind"] is False for call in calls))
        self.assertTrue(all(call[0]["max_episode_steps"] == 1000 for call in calls))
        self.assertEqual(
            [row["mean_return"] for row in report["results"]],
            [155.0, 160.0, 160.0],
        )
        self.assertEqual(
            [row["fraction_return_at_least_200"] for row in report["results"]],
            [0.5, 0.5, 0.5],
        )


if __name__ == "__main__":
    unittest.main()
