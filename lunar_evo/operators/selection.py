"""Operadores de selección de progenitores."""

import numpy as np


def tournament(fitness, k, rng, n=1):
    """Selección mediante n torneos de tamaño k con reemplazo.

    Devuelve los índices de los individuos ganadores.
    Se asume que el fitness se maximiza.
    """
    contenders = rng.integers(
        0, len(fitness), size=(n, k)
    )

    winners = np.argmax(fitness[contenders], axis=1)

    return contenders[np.arange(n), winners]


def rank_selection(fitness, rng, n=1):
    """Selecciona progenitores por rangos, sin repetirlos en el grupo."""
    fitness = np.asarray(fitness, dtype=float)
    if (
        fitness.ndim != 1
        or fitness.size == 0
        or not np.isfinite(fitness).all()
    ):
        raise ValueError("fitness debe ser un vector finito no vacio.")
    if not 1 <= n <= fitness.size:
        raise ValueError("n debe estar entre 1 y el tamano de fitness.")

    order = np.argsort(fitness, kind="stable")
    ranks = np.empty(fitness.size, dtype=float)
    start = 0
    while start < fitness.size:
        end = start + 1
        while end < fitness.size and fitness[order[end]] == fitness[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    probabilities = ranks / ranks.sum()
    return rng.choice(
        fitness.size,
        size=n,
        replace=False,
        p=probabilities,
    )
