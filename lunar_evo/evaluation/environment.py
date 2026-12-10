"""Creacion del entorno y ejecucion de episodios de LunarLander."""

import gymnasium as gym

from lunar_evo.network import Policy


def make_env(cfg):
    """Crea un entorno LunarLander discreto."""
    return gym.make(
        "LunarLander-v3",
        continuous=False,
        enable_wind=cfg["enable_wind"],
        max_episode_steps=cfg["max_episode_steps"],
    )


def run_episode(env, policy, seed):
    """Ejecuta un episodio y devuelve (retorno, pasos)."""
    obs, _ = env.reset(seed=int(seed))

    total, steps = 0.0, 0
    done = False

    while not done:

        obs, reward, terminated, truncated, _ = env.step(
            policy(obs)
        )

        total += float(reward)
        steps += 1

        done = terminated or truncated

    return total, steps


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
