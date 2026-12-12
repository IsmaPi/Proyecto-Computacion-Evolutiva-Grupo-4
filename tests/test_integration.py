"""Lo traído de las ramas Manual_lunar y work/align-current-main no cambia main por defecto."""

import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np

from lunar_evo.algorithms import run_ga
from lunar_evo.algorithms.ga_architectures import run_hierarchical
from lunar_evo.evaluation import Evaluator, episode_returns, make_env
from lunar_evo.evaluation.architecture import evaluate_architecture
from lunar_evo.evaluation.environment import VerticalVelocityTolerance
from lunar_evo.experiments import DEFAULTS, load_groups, make_config
from lunar_evo.network import init_weights


class DefaultsTests(unittest.TestCase):
    def test_new_options_are_off_by_default(self):
        self.assertFalse(DEFAULTS["reward_shaping"])
        self.assertEqual(DEFAULTS["selection"], "tournament")

    def test_make_env_is_native_unless_shaping_is_requested(self):
        cfg = make_config()
        native = make_env(cfg)
        shaped = make_env(cfg, shaping=True)
        try:
            self.assertFalse(isinstance(native, VerticalVelocityTolerance))
            self.assertIsInstance(shaped, VerticalVelocityTolerance)
        finally:
            native.close()
            shaped.close()

    def test_evaluator_uses_shaping_only_when_configured(self):
        for flag in (False, True):
            with Evaluator(make_config(reward_shaping=flag)) as ev:
                self.assertEqual(isinstance(ev.env, VerticalVelocityTolerance), flag)

    def test_validation_returns_ignore_the_shaping_flag(self):
        cfg = make_config(hidden=[[4, "tanh"]])
        w = init_weights(cfg["hidden"], np.random.default_rng(0))
        seeds = [1_000_123, 1_000_456]
        self.assertEqual(
            episode_returns(w, cfg, seeds),
            episode_returns(w, {**cfg, "reward_shaping": True}, seeds),
        )


class ShapedFitnessTests(unittest.TestCase):
    def test_shaped_fitness_differs_but_selection_score_is_native(self):
        cfg = make_config(method="hierarchical", hidden=[[4, "tanh"]], n_scenarios=2,
                          n_selection_scenarios=2, pop_size=4, patience=1, inner_budget=24)
        native = evaluate_architecture([[4, "tanh"]], cfg, seed=3)
        shaped = evaluate_architecture([[4, "tanh"]], {**cfg, "reward_shaping": True}, seed=3)
        # mismo azar y mismas partidas: los pesos pueden diferir porque el fitness cambia,
        # pero el retorno de selección debe ser el nativo de esos pesos
        cfg_eval = {**cfg, "hidden": [[4, "tanh"]]}
        from lunar_evo.evaluation import selection_scenarios
        expected = np.mean(episode_returns(shaped["weights"], cfg_eval,
                                           selection_scenarios(2)))
        self.assertAlmostEqual(shaped["selection"], expected)
        self.assertNotEqual(native["fitness"], shaped["fitness"])


class RankSelectionGATests(unittest.TestCase):
    def test_ga_with_rank_selection_respects_budget(self):
        cfg = make_config(method="ga", hidden=[[4, "tanh"]], n_scenarios=2, pop_size=6,
                          budget_episodes=60, selection="rank", crossover="blx")
        with Evaluator(cfg) as ev:
            run_ga(cfg, ev, np.random.default_rng(0))
            self.assertLessEqual(ev.episodes, 60)
            self.assertIsNotNone(ev.best_weights)

    def test_unknown_selection_is_rejected(self):
        cfg = make_config(method="ga", hidden=[[4, "tanh"]], n_scenarios=1, pop_size=4,
                          budget_episodes=40, selection="roulette")
        with Evaluator(cfg) as ev, self.assertRaisesRegex(ValueError, "selection"):
            run_ga(cfg, ev, np.random.default_rng(0))


class BestFileTests(unittest.TestCase):
    def test_best_file_matches_final_result_and_is_ignored_by_load_groups(self):
        cfg = make_config(method="hierarchical", name="t", n_scenarios=2,
                          n_selection_scenarios=2, pop_size=4, patience=1, inner_budget=24,
                          arch_pop_size=3, arch_max_generations=1, budget_episodes=10_000)
        with tempfile.TemporaryDirectory() as d:
            best_path = Path(d) / "t_s0.best.json"
            result = run_hierarchical(cfg, np.random.default_rng(0), best_path=best_path)
            (Path(d) / "t_s0.json").write_text(json.dumps({"name": "t", "seed": 0, **result}))
            best = json.loads(best_path.read_text())
            self.assertEqual(best["best"]["weights"], result["best_weights"])
            self.assertEqual(best["top"][0]["score"], result["best_fitness"])
            self.assertEqual(list(load_groups(d)), ["t"])


if __name__ == "__main__":
    unittest.main()
