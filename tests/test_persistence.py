import tempfile
import unittest
from pathlib import Path

import numpy as np

from lunar_evo.network import init_weights
from lunar_evo.persistence import load_policy, save_policy
from lunar_evo.record_demonstrations import action_from_keys


class PersistenceAndControlTests(unittest.TestCase):
    def test_policy_round_trip(self):
        hidden = [[4, "tanh"]]
        weights = init_weights(hidden, np.random.default_rng(5))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            save_policy(path, weights, hidden, {"method": "test"})
            loaded_weights, loaded_hidden, metadata = load_policy(path)

        np.testing.assert_array_equal(loaded_weights, weights)
        self.assertEqual(loaded_hidden, hidden)
        self.assertEqual(metadata["method"], "test")

    def test_keyboard_maps_to_discrete_actions(self):
        self.assertEqual(action_from_keys(False, False, False), 0)
        self.assertEqual(action_from_keys(True, False, False), 1)
        self.assertEqual(action_from_keys(False, True, False), 3)
        self.assertEqual(action_from_keys(True, True, True), 2)


if __name__ == "__main__":
    unittest.main()
