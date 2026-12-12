"""Algoritmo genético generacional con codificación real.

Optimiza los pesos de una red neuronal de arquitectura fija.

Características:
- Selección por torneo o por rangos (``selection``).
- Elitismo.
- Cruces configurables.
- Mutación gaussiana.
- Parada por convergencia o presupuesto de evaluación.
- Opcional (``fitness_resample``): partidas de fitness nuevas en cada generación, para
  que los pesos no memoricen unas partidas fijas. La élite se vuelve a evaluar con las
  partidas nuevas y el resultado es el mejor individuo de la última generación.
"""

import numpy as np

from lunar_evo.network import init_weights
from lunar_evo.operators import (
    crossover,
    get_n_parents,
    mutate,
    rank_selection,
    tournament,
)

# ============================================================
# Inicialización
# ============================================================


def initialize_population(cfg, ev, rng):
    """Genera y evalúa la población inicial."""
    candidates = [
        init_weights(cfg["hidden"], rng)
        for _ in range(cfg["pop_size"])
    ]

    population = []
    fitness = []

    for individual in candidates:
        if not ev.can_evaluate():
            break

        population.append(individual)
        fitness.append(ev.evaluate(individual))

    return population, np.array(fitness)


# ============================================================
# Reproducción
# ============================================================


def offspring(population, fitness, cfg, rng):
    """Selecciona progenitores y genera descendientes."""
    n_parents = get_n_parents(cfg)
    selection = cfg.get("selection", "tournament")
    if selection == "tournament":
        indices = tournament(
            fitness=fitness,
            k=cfg["tournament_k"],
            rng=rng,
            n=n_parents,
        )
    elif selection == "rank":
        indices = rank_selection(fitness=fitness, rng=rng, n=n_parents)
    else:
        raise ValueError(f"selection desconocida: {selection!r}")

    parents = [population[i] for i in indices]

    return crossover(parents, rng, cfg)


# ============================================================
# Reemplazo generacional
# ============================================================


def next_generation(population, fitness, cfg, ev, rng):
    """Construye la siguiente generación mediante elitismo
    y reproducción.
    """
    pop_size = cfg["pop_size"]

    # Conservación de los mejores individuos.
    elite = np.argsort(
        -fitness, kind="stable"
    )[:cfg["elitism"]]

    new_pop = [population[i] for i in elite]
    new_fit = [
        ev.evaluate(population[i]) if cfg["fitness_resample"] else fitness[i]
        for i in elite
    ]

    # Generación de nuevos individuos.
    while len(new_pop) < pop_size and ev.can_evaluate():

        children = offspring(
            population, fitness, cfg, rng
        )

        for child in children:

            if len(new_pop) >= pop_size:
                break

            if not ev.can_evaluate():
                break

            child = mutate(child, rng, cfg)

            new_pop.append(child)
            new_fit.append(ev.evaluate(child))

    return new_pop, np.array(new_fit)


# ============================================================
# Algoritmo genético
# ============================================================


def run_ga(cfg, ev, rng):
    """Ejecuta el algoritmo genético generacional."""
    pop_size = cfg["pop_size"]
    patience = cfg["patience"]
    min_delta = cfg["min_delta"]

    if not 0 <= cfg["elitism"] < pop_size:
        raise ValueError(
            "El elitismo debe estar entre 0 y pop_size - 1."
        )

    resample = cfg["fitness_resample"]

    # Población inicial.
    if resample:
        ev.resample_scenarios(rng)

    population, fitness = initialize_population(
        cfg, ev, rng
    )

    if not population:
        ev.stop_reason = "budget"
        return

    ev.log_generation(population, fitness)

    best = fitness.max()
    stale = 0

    # Bucle evolutivo.
    while ev.can_evaluate() and len(population) == pop_size:

        # Criterio de convergencia.
        if patience and stale >= patience:
            ev.stop_reason = "converged"
            break

        # Partidas nuevas: hace falta presupuesto para la élite y al menos un hijo.
        if resample:
            if not ev.can_evaluate(cfg["elitism"] + 1):
                break
            ev.resample_scenarios(rng)

        # Construcción de la siguiente generación.
        population, fitness = next_generation(
            population, fitness, cfg, ev, rng
        )

        ev.log_generation(population, fitness)

        # Seguimiento de la convergencia.
        current_best = fitness.max()

        if current_best > best + min_delta:
            best = current_best
            stale = 0
        else:
            stale += 1

    if resample:
        best_i = int(np.argmax(fitness))
        ev.keep_best(population[best_i], fitness[best_i])
