"""Creacion del entorno y ejecucion de episodios de LunarLander."""

import math

import gymnasium as gym

from lunar_evo.network import Policy

VERTICAL_VELOCITY_WEIGHT_FAR = 0.5
VERTICAL_VELOCITY_WEIGHT_NEAR = 1.5
BRAKING_ALTITUDE = 0.5
MAX_LANDING_TIME = 2.0
MIN_DESCENT_SPEED = 0.15
LANDING_ALIGNMENT_DEADBAND = 0.15
LATERAL_ACTION_REWARD = 1.0
WRONG_LATERAL_ACTION_PENALTY = 1.0
BRAKING_ACTION_REWARD = 1.0
SAFE_DESCENT_SPEED_BASE = 0.2
SAFE_DESCENT_SPEED_GAIN = 0.75
MAX_BRAKING_ANGLE = 0.35
STABLE_LANDING_REWARD = 100.0
UNSTABLE_LANDING_PENALTY = 100.0
UNLANDED_TIMEOUT_PENALTY = 100.0


class VerticalVelocityTolerance(gym.Wrapper):
    """Aumenta el peso de la velocidad vertical al acercarse a la superficie."""

    def __init__(
        self,
        env,
        far_weight=VERTICAL_VELOCITY_WEIGHT_FAR,
        near_weight=VERTICAL_VELOCITY_WEIGHT_NEAR,
        braking_altitude=BRAKING_ALTITUDE,
        max_landing_time=MAX_LANDING_TIME,
        min_descent_speed=MIN_DESCENT_SPEED,
        landing_alignment_deadband=LANDING_ALIGNMENT_DEADBAND,
        lateral_action_reward=LATERAL_ACTION_REWARD,
        wrong_lateral_action_penalty=WRONG_LATERAL_ACTION_PENALTY,
        braking_action_reward=BRAKING_ACTION_REWARD,
        safe_descent_speed_base=SAFE_DESCENT_SPEED_BASE,
        safe_descent_speed_gain=SAFE_DESCENT_SPEED_GAIN,
        max_braking_angle=MAX_BRAKING_ANGLE,
        stable_landing_reward=STABLE_LANDING_REWARD,
        unstable_landing_penalty=UNSTABLE_LANDING_PENALTY,
        timeout_penalty=UNLANDED_TIMEOUT_PENALTY,
    ):
        if (
            not math.isfinite(far_weight)
            or not math.isfinite(near_weight)
            or not math.isfinite(braking_altitude)
            or not math.isfinite(max_landing_time)
            or not math.isfinite(min_descent_speed)
            or not math.isfinite(landing_alignment_deadband)
            or not math.isfinite(lateral_action_reward)
            or not math.isfinite(wrong_lateral_action_penalty)
            or not math.isfinite(braking_action_reward)
            or not math.isfinite(safe_descent_speed_base)
            or not math.isfinite(safe_descent_speed_gain)
            or not math.isfinite(max_braking_angle)
            or not math.isfinite(stable_landing_reward)
            or not math.isfinite(unstable_landing_penalty)
            or not math.isfinite(timeout_penalty)
            or far_weight < 0
            or near_weight < far_weight
            or braking_altitude <= 0
            or max_landing_time <= 0
            or min_descent_speed <= 0
            or landing_alignment_deadband < 0
            or lateral_action_reward < 0
            or wrong_lateral_action_penalty < 0
            or braking_action_reward < 0
            or safe_descent_speed_base < 0
            or safe_descent_speed_gain < 0
            or max_braking_angle <= 0
            or stable_landing_reward < 0
            or unstable_landing_penalty < 0
            or timeout_penalty < 0
        ):
            raise ValueError(
                "Se requieren pesos finitos no negativos, una altura de "
                "frenado positiva y umbrales de aterrizaje validos."
            )
        super().__init__(env)
        self.far_weight = far_weight
        self.near_weight = near_weight
        self.braking_altitude = braking_altitude
        self.max_landing_time = max_landing_time
        self.min_descent_speed = min_descent_speed
        self.landing_alignment_deadband = landing_alignment_deadband
        self.lateral_action_reward = lateral_action_reward
        self.wrong_lateral_action_penalty = wrong_lateral_action_penalty
        self.braking_action_reward = braking_action_reward
        self.safe_descent_speed_base = safe_descent_speed_base
        self.safe_descent_speed_gain = safe_descent_speed_gain
        self.max_braking_angle = max_braking_angle
        self.stable_landing_reward = stable_landing_reward
        self.unstable_landing_penalty = unstable_landing_penalty
        self.timeout_penalty = timeout_penalty
        self.previous_observation = None
        self.first_step = True

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_observation = observation
        self.first_step = True
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(
            action
        )

        crashed = terminated and reward < 0
        native_success = terminated and reward > 0
        if not crashed and self.previous_observation is not None:
            reward += self._action_guidance_reward(
                action,
                self.previous_observation,
            )
        if (
            self.previous_observation is not None
            and not self.first_step
            and not crashed
        ):
            reward += (
                self._velocity_potential(observation)
                - self._velocity_potential(self.previous_observation)
            )

        info = dict(info)
        stable_contact = (
            observation[6] >= 0.5
            and observation[7] >= 0.5
            and abs(float(observation[2])) <= 0.15
            and abs(float(observation[3])) <= 0.15
            and abs(float(observation[5])) <= 0.1
        )
        stable_landing = stable_contact and not crashed

        if stable_landing and not terminated:
            reward += self.stable_landing_reward
            terminated = True
            truncated = False

        if native_success and not stable_landing:
            reward -= self.unstable_landing_penalty

        if truncated and not terminated and not stable_landing:
            reward -= self.timeout_penalty

        if terminated or truncated:
            info["stable_landing"] = bool(stable_landing)
            info["termination_reason"] = (
                "stable_landing"
                if stable_landing
                else "timeout"
                if truncated and not terminated
                else "failure"
            )

        self.previous_observation = observation
        self.first_step = False
        return observation, reward, terminated, truncated, info

    def _velocity_potential(self, observation):
        horizontal_speed = float(observation[2])
        vertical_speed = float(observation[3])
        altitude = max(float(observation[1]), 0.0)
        proximity = min(
            1.0,
            max(0.0, 1.0 - altitude / self.braking_altitude),
        )
        weight = self.far_weight + proximity * (
            self.near_weight - self.far_weight
        )
        original = -100.0 * math.hypot(
            horizontal_speed,
            vertical_speed,
        )
        tolerant = -100.0 * math.hypot(
            horizontal_speed,
            weight * vertical_speed,
        )
        return tolerant - original

    def _action_guidance_reward(self, action, observation):
        altitude = max(float(observation[1]), 0.0)
        horizontal_speed = float(observation[2])
        vertical_speed = float(observation[3])
        angle = float(observation[4])
        reward = 0.0

        safe_descent_speed = (
            self.safe_descent_speed_base
            + self.safe_descent_speed_gain * math.sqrt(altitude)
        )
        if (
            action == 2
            and vertical_speed < -safe_descent_speed
            and abs(angle) <= self.max_braking_angle
        ):
            reward += self.braking_action_reward

        if action in (1, 3):
            time_to_ground = min(
                self.max_landing_time,
                altitude / max(-vertical_speed, self.min_descent_speed),
            )
            predicted_landing_x = (
                float(observation[0]) + horizontal_speed * time_to_ground
            )
            horizontal_push = (
                (-1.0 if action == 1 else 1.0) * math.cos(angle)
            )
            if (
                abs(predicted_landing_x)
                > self.landing_alignment_deadband
                and abs(horizontal_push) >= 0.2
            ):
                reward += (
                    self.lateral_action_reward
                    if predicted_landing_x * horizontal_push < 0
                    else -self.wrong_lateral_action_penalty
                )
        return reward


def make_env(cfg, render_mode=None):
    """Crea un entorno LunarLander discreto."""
    env = gym.make(
        "LunarLander-v3",
        continuous=False,
        enable_wind=cfg["enable_wind"],
        max_episode_steps=cfg["max_episode_steps"],
        render_mode=render_mode,
    )
    return VerticalVelocityTolerance(
        env,
        far_weight=cfg.get(
            "vertical_velocity_weight_far",
            cfg.get(
                "vertical_velocity_weight",
                VERTICAL_VELOCITY_WEIGHT_FAR,
            ),
        ),
        near_weight=cfg.get(
            "vertical_velocity_weight_near",
            VERTICAL_VELOCITY_WEIGHT_NEAR,
        ),
        braking_altitude=cfg.get(
            "braking_altitude",
            BRAKING_ALTITUDE,
        ),
        max_landing_time=cfg.get(
            "max_landing_time",
            MAX_LANDING_TIME,
        ),
        min_descent_speed=cfg.get(
            "min_descent_speed",
            MIN_DESCENT_SPEED,
        ),
        landing_alignment_deadband=cfg.get(
            "landing_alignment_deadband",
            LANDING_ALIGNMENT_DEADBAND,
        ),
        lateral_action_reward=cfg.get(
            "lateral_action_reward",
            LATERAL_ACTION_REWARD,
        ),
        wrong_lateral_action_penalty=cfg.get(
            "wrong_lateral_action_penalty",
            WRONG_LATERAL_ACTION_PENALTY,
        ),
        braking_action_reward=cfg.get(
            "braking_action_reward",
            BRAKING_ACTION_REWARD,
        ),
        safe_descent_speed_base=cfg.get(
            "safe_descent_speed_base",
            SAFE_DESCENT_SPEED_BASE,
        ),
        safe_descent_speed_gain=cfg.get(
            "safe_descent_speed_gain",
            SAFE_DESCENT_SPEED_GAIN,
        ),
        max_braking_angle=cfg.get(
            "max_braking_angle",
            MAX_BRAKING_ANGLE,
        ),
        stable_landing_reward=cfg.get(
            "stable_landing_reward",
            STABLE_LANDING_REWARD,
        ),
        unstable_landing_penalty=cfg.get(
            "unstable_landing_penalty",
            UNSTABLE_LANDING_PENALTY,
        ),
        timeout_penalty=cfg.get(
            "timeout_penalty",
            UNLANDED_TIMEOUT_PENALTY,
        ),
    )


def run_episode(env, policy, seed):
    """Ejecuta un episodio y devuelve (retorno, pasos)."""
    total, steps, _ = run_episode_details(env, policy, seed)
    return total, steps


def run_episode_details(env, policy, seed):
    """Ejecuta un episodio y devuelve retorno, pasos e informacion final."""
    obs, _ = env.reset(seed=int(seed))

    total, steps = 0.0, 0
    final_info = {}
    done = False

    while not done:

        obs, reward, terminated, truncated, final_info = env.step(
            policy(obs)
        )

        total += float(reward)
        steps += 1

        done = terminated or truncated

    return total, steps, final_info


def episode_results(weights, cfg, scenarios, env=None):
    """Devuelve (retorno, pasos) por escenario.

    No contabiliza presupuesto.
    """
    owns_env = env is None

    if owns_env:
        env = make_env(cfg)

    try:
        policy = Policy(weights, cfg["hidden"])

        return [
            run_episode(env, policy, seed)
            for seed in scenarios
        ]

    finally:
        if owns_env:
            env.close()


def episode_returns(weights, cfg, scenarios, env=None):
    """Devuelve solo los retornos; conserva la interfaz original."""
    return [
        ret
        for ret, _ in episode_results(
            weights,
            cfg,
            scenarios,
            env,
        )
    ]
