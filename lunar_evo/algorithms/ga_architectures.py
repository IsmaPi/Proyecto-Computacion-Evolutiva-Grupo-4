"""Algoritmo evolutivo jerárquico de arquitecturas neuronales.

Nivel superior:
    Programación genética guiada por gramáticas (PGGG).

Nivel inferior:
    Algoritmo genético de optimización de pesos.

Características:
    - Inicialización GBIM.
    - Selección por torneo.
    - Cruce de Whigham.
    - Mutación GBM.
    - Reemplazo generacional con elitismo.
    - Control por búsqueda aleatoria.
    - Parada por convergencia, generaciones o presupuesto.
"""

import time

import numpy as np

from lunar_evo.architectures import (
    LENGTHS,
    START,
    architecture_diversity,
    architecture_key,
    decode,
    gbim,
    gbm_mutation,
    whigham_crossover,
)
from lunar_evo.evaluation.architecture import (
    ArchitectureEvaluator,
)
from lunar_evo.network import describe, n_params
from lunar_evo.operators import tournament

# ============================================================
# Validación
# ============================================================


def validate_config(cfg):
    """Comprueba la configuración del algoritmo."""

    pop_size = cfg["arch_pop_size"]
    elitism = cfg["arch_elitism"]

    if pop_size < 1:
        raise ValueError(
            "arch_pop_size debe ser positivo."
        )

    if not 0 <= elitism < pop_size:
        raise ValueError(
            "arch_elitism debe estar entre 0 y arch_pop_size - 1."
        )

    if cfg["max_depth"] < LENGTHS[START]:
        raise ValueError(
            "max_depth es insuficiente para la gramática."
        )

    if cfg["arch_tournament_k"] < 1:
        raise ValueError(
            "arch_tournament_k debe ser positivo."
        )

    for key in (
        "arch_p_crossover",
        "arch_p_mutation",
        "arch_alpha",
    ):
        if not 0 <= cfg[key] <= 1:
            raise ValueError(
                f"{key} debe pertenecer a [0, 1]."
            )

    if cfg["n_scenarios"] < 1:
        raise ValueError(
            "n_scenarios debe ser positivo."
        )

    if cfg["n_selection_scenarios"] < 1:
        raise ValueError(
            "n_selection_scenarios debe ser positivo."
        )

    if cfg["inner_budget"] < cfg["n_scenarios"]:
        raise ValueError(
            "inner_budget no permite evaluar ningún individuo."
        )

    if cfg["budget_episodes"] < 1:
        raise ValueError(
            "budget_episodes debe ser positivo."
        )

    if cfg["n_workers"] < 1:
        raise ValueError(
            "n_workers debe ser positivo."
        )

    if cfg["arch_patience"] < 0:
        raise ValueError(
            "arch_patience no puede ser negativo."
        )

    if cfg["arch_max_generations"] < 0:
        raise ValueError(
            "arch_max_generations no puede ser negativo."
        )

    if cfg.get("arch_min_delta", 0.0) < 0:
        raise ValueError(
            "arch_min_delta no puede ser negativo."
        )


# ============================================================
# Inicialización
# ============================================================


def initialize_population(cfg, rng):
    """Genera la población inicial mediante GBIM."""

    return [
        gbim(rng, cfg["max_depth"])
        for _ in range(cfg["arch_pop_size"])
    ]


# ============================================================
# Reproducción
# ============================================================


def offspring(population, scores, cfg, rng):
    """Selecciona dos progenitores y genera dos descendientes."""

    D = cfg["max_depth"]

    # Selección por torneo.
    i, j = tournament(
        fitness=scores,
        k=cfg["arch_tournament_k"],
        rng=rng,
        n=2,
    )

    parent1 = population[i]
    parent2 = population[j]

    # Cruce.
    if rng.random() < cfg["arch_p_crossover"]:

        children = whigham_crossover(
            parent1,
            parent2,
            rng,
            D,
        )

    else:
        children = (
            parent1.copy(),
            parent2.copy(),
        )

    # Mutación independiente de cada descendiente.
    return [
        gbm_mutation(
            child,
            rng,
            D,
            ensure_change=cfg.get(
                "arch_ensure_mutation_change",
                False,
            ),
        )
        if rng.random() < cfg["arch_p_mutation"]
        else child
        for child in children
    ]


def breed(population, scores, n, cfg, rng):
    """Genera n descendientes mediante PGGG o búsqueda aleatoria."""

    # Experimento de control: búsqueda aleatoria.
    if cfg["arch_search"] == "random":

        return [
            gbim(rng, cfg["max_depth"])
            for _ in range(n)
        ]

    # Reproducción evolutiva.
    scores = np.asarray(scores)
    children = []

    while len(children) < n:

        children.extend(
            offspring(
                population,
                scores,
                cfg,
                rng,
            )
        )

    return children[:n]


# ============================================================
# Reemplazo generacional
# ============================================================


def next_generation(
    population,
    scores,
    evaluator,
    generation,
    cfg,
    rng,
):
    """Construye y evalúa la siguiente generación.

    Devuelve None si no hay presupuesto suficiente.
    """

    # Selección de la élite.
    elite = np.argsort(
        -np.asarray(scores),
        kind="stable",
    )[:cfg["arch_elitism"]]

    new_population = [
        population[i]
        for i in elite
    ]

    new_scores = [
        scores[i]
        for i in elite
    ]

    # Generación de descendientes.
    n_children = len(population) - len(elite)

    children = breed(
        population,
        scores,
        n_children,
        cfg,
        rng,
    )

    # Evaluación de descendientes.
    child_scores = evaluator.evaluate(
        children,
        generation,
    )

    if child_scores is None:
        return None

    new_population.extend(children)
    new_scores.extend(child_scores)

    return new_population, new_scores


# ============================================================
# Estadísticas
# ============================================================


def generation_stats(
    population,
    scores,
    evaluator,
    generation,
    elapsed,
):
    """Calcula las estadísticas de una generación."""

    architectures = [
        decode(tree)
        for tree in population
    ]

    params = [
        n_params(hidden)
        for hidden in architectures
    ]

    layers = [
        len(hidden)
        for hidden in architectures
    ]

    unique = {
        architecture_key(tree)
        for tree in population
    }

    return {
        "generation": generation,

        # Coste.
        "episodes": evaluator.episodes,
        "train_episodes": evaluator.train_episodes,
        "selection_episodes": evaluator.selection_episodes,
        "env_steps": evaluator.env_steps,
        "train_env_steps": evaluator.train_env_steps,
        "selection_env_steps": evaluator.selection_env_steps,
        "remaining_budget": evaluator.remaining_budget,
        "time_s": round(elapsed, 2),

        # Fitness arquitectónico.
        "best": float(np.max(scores)),
        "best_so_far": evaluator.best_entry["score"],
        "median": float(np.median(scores)),
        "mean": float(np.mean(scores)),
        "worst": float(np.min(scores)),
        "std": float(np.std(scores)),

        # Diversidad.
        "n_unique": len(unique),
        "diversity": architecture_diversity(population),
        "n_evaluated": len(evaluator.cache),

        # Complejidad.
        "mean_layers": float(np.mean(layers)),
        "mean_params": float(np.mean(params)),
        "min_params": int(np.min(params)),
        "max_params": int(np.max(params)),

        # Composición de la población.
        "architectures": [
            describe(hidden)
            for hidden in architectures
        ],
    }


# ============================================================
# Resultados
# ============================================================


def build_result(
    evaluator,
    generations,
    stop_reason,
    elapsed,
):
    """Construye el resumen final de la ejecución."""

    best = evaluator.best_entry

    return {
        # Coste.
        "episodes_used": evaluator.episodes,
        "train_episodes": evaluator.train_episodes,
        "selection_episodes": evaluator.selection_episodes,
        "env_steps": evaluator.env_steps,
        "train_env_steps": evaluator.train_env_steps,
        "selection_env_steps": evaluator.selection_env_steps,
        "remaining_budget": evaluator.remaining_budget,
        "wall_time_s": round(elapsed, 2),

        # Terminación.
        "stop_reason": stop_reason,

        # Mejor arquitectura.
        "best_fitness": best["score"],
        "best_selection": best["selection"],
        "best_train_fitness": best["fitness"],
        "best_found_at_episode": best["episodes_cum"],
        "best_architecture": best["architecture"],
        "best_hidden": best["hidden"],
        "best_weights": best["weights"],
        "best_n_params": best["n_params"],
        "best_inner_seed": best["inner_seed"],

        # Exploración.
        "n_architectures_evaluated": len(evaluator.cache),

        # Historial.
        "evaluations": [
            [entry["episodes_cum"], entry["score"]]
            for entry in evaluator.history
        ],

        "generations": generations,
        "architectures": evaluator.history,
    }


# ============================================================
# Algoritmo jerárquico
# ============================================================


def run_hierarchical(cfg, rng):
    """Ejecuta PGGG con optimización interna de pesos."""

    validate_config(cfg)

    start = time.perf_counter()

    generations = []

    patience = cfg["arch_patience"]
    max_generations = cfg["arch_max_generations"]
    min_delta = cfg.get("arch_min_delta", 0.0)

    stop_reason = "max_generations"

    with ArchitectureEvaluator(cfg, rng) as evaluator:

        # ----------------------------------------------------
        # Población inicial
        # ----------------------------------------------------

        population = initialize_population(cfg, rng)

        scores = evaluator.evaluate(
            population,
            generation=0,
        )

        if scores is None:
            raise ValueError(
                "El presupuesto no alcanza para evaluar "
                "la población inicial."
            )

        generations.append(
            generation_stats(
                population,
                scores,
                evaluator,
                generation=0,
                elapsed=time.perf_counter() - start,
            )
        )

        best = max(scores)
        stale = 0

        # ----------------------------------------------------
        # Bucle evolutivo
        # ----------------------------------------------------

        for generation in range(1, max_generations + 1):

            # Criterio de convergencia.
            if patience and stale >= patience:

                stop_reason = "converged"
                break

            # Nueva generación.
            result = next_generation(
                population,
                scores,
                evaluator,
                generation,
                cfg,
                rng,
            )

            # Presupuesto insuficiente.
            if result is None:

                stop_reason = "budget"
                break

            population, scores = result

            # Registro de estadísticas.
            generations.append(
                generation_stats(
                    population,
                    scores,
                    evaluator,
                    generation,
                    elapsed=time.perf_counter() - start,
                )
            )

            # Seguimiento de la convergencia.
            current_best = max(scores)

            if current_best > best + min_delta:

                best = current_best
                stale = 0

            else:
                stale += 1

    # --------------------------------------------------------
    # Resultados
    # --------------------------------------------------------

    return build_result(
        evaluator,
        generations,
        stop_reason,
        elapsed=time.perf_counter() - start,
    )
