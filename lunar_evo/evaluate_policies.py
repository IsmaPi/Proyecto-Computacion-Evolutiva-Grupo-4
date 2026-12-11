"""Evalua uno o varios modelos en exactamente las mismas semillas."""

import argparse
import json
from pathlib import Path

import numpy as np

from lunar_evo.network import Policy
from lunar_evo.persistence import load_policy


def evaluate_models(model_paths, episodes, seed, enable_wind, max_episode_steps):
    """Evalua cada politica en la misma lista reproducible de escenarios."""
    from lunar_evo.evaluation.environment import (
        BRAKING_ALTITUDE,
        BRAKING_ACTION_REWARD,
        LANDING_ALIGNMENT_DEADBAND,
        LATERAL_ACTION_REWARD,
        MAX_LANDING_TIME,
        MAX_BRAKING_ANGLE,
        MIN_DESCENT_SPEED,
        SAFE_DESCENT_SPEED_BASE,
        SAFE_DESCENT_SPEED_GAIN,
        STABLE_LANDING_REWARD,
        UNSTABLE_LANDING_PENALTY,
        UNLANDED_TIMEOUT_PENALTY,
        VERTICAL_VELOCITY_WEIGHT_FAR,
        VERTICAL_VELOCITY_WEIGHT_NEAR,
        WRONG_LATERAL_ACTION_PENALTY,
        make_env,
        run_episode_details,
    )

    seeds = list(range(seed, seed + episodes))
    cfg = {
        "enable_wind": enable_wind,
        "max_episode_steps": max_episode_steps,
    }
    results = []

    for model_path in model_paths:
        weights, hidden, metadata = load_policy(model_path)
        policy = Policy(weights, hidden)
        env = make_env(cfg)
        try:
            outcomes = [
                run_episode_details(env, policy, scenario_seed)
                for scenario_seed in seeds
            ]
        finally:
            env.close()

        returns = np.asarray([outcome[0] for outcome in outcomes])
        steps = np.asarray([outcome[1] for outcome in outcomes])
        termination_reasons = [
            outcome[2].get("termination_reason", "unknown")
            for outcome in outcomes
        ]
        results.append({
            "model": str(model_path),
            "method": metadata.get("method", "unknown"),
            "episodes": episodes,
            "seed_start": seed,
            "mean_return": float(returns.mean()),
            "std_return": float(returns.std()),
            "median_return": float(np.median(returns)),
            "min_return": float(returns.min()),
            "max_return": float(returns.max()),
            "fraction_return_at_least_200": float(np.mean(returns >= 200)),
            "mean_steps": float(steps.mean()),
            "stable_landings": termination_reasons.count("stable_landing"),
            "stable_landing_rate": float(
                termination_reasons.count("stable_landing") / episodes
            ),
            "timeouts": termination_reasons.count("timeout"),
            "failures": termination_reasons.count("failure"),
        })

    return {
        "environment": {
            "id": "LunarLander-v3",
            "enable_wind": enable_wind,
            "max_episode_steps": max_episode_steps,
            "vertical_velocity_weight_far": VERTICAL_VELOCITY_WEIGHT_FAR,
            "vertical_velocity_weight_near": VERTICAL_VELOCITY_WEIGHT_NEAR,
            "braking_altitude": BRAKING_ALTITUDE,
            "landing_alignment_deadband": LANDING_ALIGNMENT_DEADBAND,
            "lateral_action_reward": LATERAL_ACTION_REWARD,
            "wrong_lateral_action_penalty": WRONG_LATERAL_ACTION_PENALTY,
            "braking_action_reward": BRAKING_ACTION_REWARD,
            "max_landing_time": MAX_LANDING_TIME,
            "min_descent_speed": MIN_DESCENT_SPEED,
            "safe_descent_speed_base": SAFE_DESCENT_SPEED_BASE,
            "safe_descent_speed_gain": SAFE_DESCENT_SPEED_GAIN,
            "max_braking_angle": MAX_BRAKING_ANGLE,
            "stable_landing_reward": STABLE_LANDING_REWARD,
            "unstable_landing_penalty": UNSTABLE_LANDING_PENALTY,
            "timeout_penalty": UNLANDED_TIMEOUT_PENALTY,
        },
        "seeds": seeds,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="Uno o mas modelos .npz.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3_000_000)
    parser.add_argument("--enable-wind", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--output", help="Guarda el resumen en JSON.")
    args = parser.parse_args()
    if (
        args.episodes < 1
        or args.seed < 0
        or args.max_episode_steps < 1
        or args.seed + args.episodes > 2**32
    ):
        parser.error(
            "--episodes, --max-episode-steps deben ser positivos "
            "y las semillas deben caber en 32 bits."
        )

    report = evaluate_models(
        [Path(path) for path in args.models],
        args.episodes,
        args.seed,
        args.enable_wind,
        args.max_episode_steps,
    )
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
