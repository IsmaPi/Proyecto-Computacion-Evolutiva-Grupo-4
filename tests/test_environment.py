import unittest

import gymnasium as gym
import numpy as np

from lunar_evo.evaluation.environment import VerticalVelocityTolerance


class VelocitySequenceEnv(gym.Env):
    observation_space = gym.spaces.Box(
        low=-10,
        high=10,
        shape=(8,),
        dtype=np.float32,
    )
    action_space = gym.spaces.Discrete(1)

    def __init__(self, height=0.75):
        self.height = height

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.game_over = False
        observation = np.zeros(8, dtype=np.float32)
        observation[1] = self.height
        return observation, {}

    def step(self, action):
        self.steps += 1
        observation = np.zeros(8, dtype=np.float32)
        observation[1] = self.height
        observation[3] = -float(self.steps)
        if self.steps == 2:
            return observation, -100.0, False, False, {}
        return observation, 0.0, False, False, {}


class ActionGuidanceEnv(gym.Env):
    observation_space = gym.spaces.Box(
        low=-10,
        high=10,
        shape=(8,),
        dtype=np.float32,
    )
    action_space = gym.spaces.Discrete(4)

    def __init__(self, *, x=0.5, y=0.75, vx=0.0, vy=0.0, angle=0.0):
        self.observation = np.zeros(8, dtype=np.float32)
        self.observation[:5] = [x, y, vx, vy, angle]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation.copy(), {}

    def step(self, action):
        return self.observation.copy(), 0.0, False, False, {}


class CrashSequenceEnv(VelocitySequenceEnv):
    def step(self, action):
        self.steps += 1
        observation = np.zeros(8, dtype=np.float32)
        observation[1] = self.height
        observation[3] = -float(self.steps)
        if self.steps == 2:
            self.game_over = True
            return observation, -100.0, True, False, {}
        return observation, 0.0, False, False, {}


class StableContactEnv(gym.Env):
    observation_space = gym.spaces.Box(
        low=-10,
        high=10,
        shape=(8,),
        dtype=np.float32,
    )
    action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        observation = np.zeros(8, dtype=np.float32)
        observation[6:] = 1.0
        return observation, 0.0, False, False, {}


class TimeoutEnv(StableContactEnv):
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.steps = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        return np.zeros(8, dtype=np.float32), 0.0, False, self.steps == 2, {}


class QuietTiltedContactEnv(StableContactEnv):
    def step(self, action):
        observation = np.zeros(8, dtype=np.float32)
        observation[4] = 0.5
        observation[6:] = 1.0
        return observation, 0.0, False, False, {}


class OneLegNativeSuccessEnv(gym.Env):
    observation_space = gym.spaces.Box(
        low=-10,
        high=10,
        shape=(8,),
        dtype=np.float32,
    )
    action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        observation = np.zeros(8, dtype=np.float32)
        observation[7] = 1.0
        return observation, 100.0, True, False, {}


class EnvironmentRewardTests(unittest.TestCase):
    def test_vertical_velocity_penalty_is_halved_far_from_surface(self):
        env = VerticalVelocityTolerance(VelocitySequenceEnv())
        env.reset()
        env.step(0)
        _, reward, _, _, _ = env.step(0)

        self.assertAlmostEqual(reward, -50.0)

    def test_rewards_lateral_action_toward_predicted_pad_position(self):
        left_env = VerticalVelocityTolerance(ActionGuidanceEnv(x=0.5))
        right_env = VerticalVelocityTolerance(ActionGuidanceEnv(x=0.5))
        left_env.reset()
        right_env.reset()

        _, left_reward, _, _, _ = left_env.step(1)
        _, right_reward, _, _, _ = right_env.step(3)

        self.assertEqual(left_reward, 1.0)
        self.assertEqual(right_reward, -1.0)

    def test_rewards_main_engine_only_above_safe_descent_speed(self):
        braking_env = VerticalVelocityTolerance(
            ActionGuidanceEnv(y=0.75, vy=-1.0)
        )
        slow_env = VerticalVelocityTolerance(
            ActionGuidanceEnv(y=0.75, vy=-0.5)
        )
        braking_env.reset()
        slow_env.reset()

        _, braking_reward, _, _, _ = braking_env.step(2)
        _, slow_reward, _, _, _ = slow_env.step(2)

        self.assertEqual(braking_reward, 1.0)
        self.assertEqual(slow_reward, 0.0)

    def test_vertical_velocity_penalty_increases_near_surface(self):
        env = VerticalVelocityTolerance(VelocitySequenceEnv(height=0.0))
        env.reset()
        env.step(0)
        _, reward, _, _, _ = env.step(0)

        self.assertAlmostEqual(reward, -150.0)

    def test_body_crash_penalty_is_preserved(self):
        env = VerticalVelocityTolerance(CrashSequenceEnv())
        env.reset()
        env.step(0)
        _, reward, terminated, _, _ = env.step(0)

        self.assertTrue(terminated)
        self.assertEqual(reward, -100.0)

    def test_rewards_and_ends_a_quiet_two_leg_landing_immediately(self):
        env = VerticalVelocityTolerance(StableContactEnv())
        env.reset()
        _, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(reward, 100.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["stable_landing"])
        self.assertEqual(info["termination_reason"], "stable_landing")

    def test_quiet_two_leg_landing_does_not_require_level_orientation(self):
        env = VerticalVelocityTolerance(QuietTiltedContactEnv())
        env.reset()
        _, reward, terminated, _, info = env.step(0)

        self.assertEqual(reward, 100.0)
        self.assertTrue(terminated)
        self.assertTrue(info["stable_landing"])

    def test_penalizes_timeout_without_stable_contact(self):
        env = VerticalVelocityTolerance(TimeoutEnv())
        env.reset()
        env.step(0)
        _, reward, terminated, truncated, info = env.step(0)

        self.assertEqual(reward, -100.0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["stable_landing"])
        self.assertEqual(info["termination_reason"], "timeout")

    def test_removes_native_bonus_from_unstable_one_leg_landing(self):
        env = VerticalVelocityTolerance(OneLegNativeSuccessEnv())
        env.reset()
        _, reward, terminated, truncated, info = env.step(0)

        self.assertEqual(reward, 0.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["stable_landing"])
        self.assertEqual(info["termination_reason"], "failure")

    def test_rejects_out_of_range_tolerance(self):
        with self.assertRaisesRegex(ValueError, "pesos finitos"):
            VerticalVelocityTolerance(
                VelocitySequenceEnv(),
                far_weight=1.5,
                near_weight=1.0,
            )


if __name__ == "__main__":
    unittest.main()
