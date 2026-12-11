"""Entrena pesos con el algoritmo genetico sobre una arquitectura fija."""

import argparse

import numpy as np

from lunar_evo.cli_utils import parse_hidden
from lunar_evo.persistence import save_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="models/genetic.npz")
    parser.add_argument("--hidden", default="16:tanh")
    parser.add_argument("--budget-episodes", type=int, default=12000)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--scenarios", type=int, default=6)
    parser.add_argument(
        "--selection",
        choices=("rank", "tournament"),
        default="rank",
    )
    parser.add_argument("--tournament-k", type=int, default=3)
    parser.add_argument("--elitism", type=int, default=1)
    parser.add_argument(
        "--crossover",
        choices=("none", "uniform", "arithmetic", "blx", "morphological"),
        default="blx",
    )
    parser.add_argument("--crossover-probability", type=float, default=0.8)
    parser.add_argument("--blx-alpha", type=float, default=0.5)
    parser.add_argument("--mmx-parents", type=int, default=3)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--mutation-sigma", type=float, default=0.1)
    parser.add_argument("--weight-clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-wind", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    args = parser.parse_args()

    try:
        hidden = parse_hidden(args.hidden)
    except ValueError as exc:
        parser.error(str(exc))
    if args.population < 2:
        parser.error("--population debe ser al menos 2.")
    if not 0 <= args.elitism < args.population:
        parser.error("--elitism debe estar entre 0 y population - 1.")
    if args.scenarios < 1 or args.budget_episodes < (
        args.population * args.scenarios
    ):
        parser.error(
            "--budget-episodes debe cubrir la poblacion inicial completa."
        )
    if args.tournament_k < 1 or args.max_episode_steps < 1:
        parser.error("--tournament-k y --max-episode-steps deben ser positivos.")
    if args.patience < 0 or args.min_delta < 0:
        parser.error("--patience y --min-delta no pueden ser negativos.")
    if not 0 <= args.crossover_probability <= 1:
        parser.error("--crossover-probability debe estar entre 0 y 1.")
    if args.mutation_rate < 0 or args.mutation_rate > 1:
        parser.error("--mutation-rate debe estar entre 0 y 1.")
    if args.mutation_sigma < 0 or args.weight_clip <= 0:
        parser.error("--mutation-sigma debe ser >= 0 y --weight-clip > 0.")
    if (
        not np.isfinite(args.blx_alpha)
        or args.blx_alpha < 0
        or not np.isfinite(args.mutation_sigma)
        or not np.isfinite(args.weight_clip)
        or not np.isfinite(args.min_delta)
        or not np.isfinite(args.crossover_probability)
        or not np.isfinite(args.mutation_rate)
        or args.seed < 0
    ):
        parser.error(
            "Los parametros numericos deben ser finitos y no negativos "
            "(weight-clip debe ser positivo)."
        )
    if args.scenarios > 5000:
        parser.error("--scenarios no puede superar 5000.")
    if args.crossover == "morphological" and (
        args.mmx_parents < 3 or args.mmx_parents % 2 == 0
    ):
        parser.error("--mmx-parents debe ser impar y al menos 3.")

    from lunar_evo.algorithms.ga_weights import run_ga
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
    )
    from lunar_evo.evaluation.evaluator import Evaluator

    cfg = {
        "hidden": hidden,
        "enable_wind": args.enable_wind,
        "max_episode_steps": args.max_episode_steps,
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
        "n_scenarios": args.scenarios,
        "budget_episodes": args.budget_episodes,
        "pop_size": args.population,
        "selection": args.selection,
        "tournament_k": args.tournament_k,
        "elitism": args.elitism,
        "crossover": args.crossover,
        "p_crossover": args.crossover_probability,
        "blx_alpha": args.blx_alpha,
        "mmx_parents": args.mmx_parents,
        "mutation_rate": args.mutation_rate,
        "mutation_sigma": args.mutation_sigma,
        "weight_clip": args.weight_clip,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "save_evaluation_details": False,
        "save_improvement_weights": False,
    }

    with Evaluator(cfg) as evaluator:
        run_ga(cfg, evaluator, np.random.default_rng(args.seed))
        result = evaluator.result()

    if result["best_weights"] is None:
        raise RuntimeError("El algoritmo genetico no produjo una politica.")
    save_policy(
        args.output,
        result["best_weights"],
        hidden,
        {
            "method": "genetic_algorithm",
            "seed": args.seed,
            "config": cfg,
            "training": {
                "best_fitness": result["best_fitness"],
                "episodes_used": result["episodes_used"],
                "env_steps": result["env_steps"],
                "stop_reason": result["stop_reason"],
            },
            "top_candidates": result["top_candidates"],
        },
    )
    generation_count = len(result["generations"]) - 1
    print(
        f"Modelo guardado en {args.output}; "
        f"fitness={result['best_fitness']:.2f}, "
        f"episodios={result['episodes_used']}, "
        f"generaciones={generation_count}, "
        f"individuos={len(result['evaluations'])}, "
        f"seleccion={args.selection}, "
        f"cruce={args.crossover}, "
        f"archivo_top={len(result['top_candidates'])}, "
        f"parada={result['stop_reason']}"
    )


if __name__ == "__main__":
    main()
