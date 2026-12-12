import tempfile
import unittest
from pathlib import Path

import numpy as np

from lunar_evo.demonstrations import (
    load_demonstrations,
    save_demonstrations,
    validate_demonstrations,
)


def sample_dataset():
    return {
        "observations": np.zeros((4, 8), dtype=np.float32),
        "actions": np.array([0, 1, 2, 3], dtype=np.int64),
        "episode_ids": np.array([0, 0, 1, 1], dtype=np.int64),
        "episode_seeds": np.array([10, 10, 11, 11], dtype=np.int64),
        "rewards": np.zeros(4, dtype=np.float32),
        "terminated": np.array([False, True, False, True]),
        "truncated": np.zeros(4, dtype=np.bool_),
    }


class DemonstrationTests(unittest.TestCase):
    def test_round_trip_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demonstrations.npz"
            save_demonstrations(path, sample_dataset())
            loaded = load_demonstrations(path)

        np.testing.assert_array_equal(
            loaded["observations"],
            sample_dataset()["observations"],
        )
        np.testing.assert_array_equal(
            loaded["actions"],
            sample_dataset()["actions"],
        )

    def test_rejects_mixed_seeds_within_episode(self):
        dataset = sample_dataset()
        dataset["episode_seeds"][1] = 999
        with self.assertRaisesRegex(ValueError, "varias semillas"):
            validate_demonstrations(dataset)

    def test_does_not_overwrite_without_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demonstrations.npz"
            save_demonstrations(path, sample_dataset())
            with self.assertRaises(FileExistsError):
                save_demonstrations(path, sample_dataset())


if __name__ == "__main__":
    unittest.main()
