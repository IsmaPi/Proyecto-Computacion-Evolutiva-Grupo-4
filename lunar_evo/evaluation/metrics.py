"""Metricas de poblaciones de pesos de arquitectura fija."""

import numpy as np


def population_diversity(population):
    """Distancia RMS media de los individuos al centroide."""
    pop = np.asarray(population, dtype=float)

    if pop.ndim != 2 or not pop.size:
        raise ValueError(
            "Se esperaba una poblacion no vacia "
            "de vectores de pesos."
        )

    deviations = pop - pop.mean(axis=0)

    return float(
        np.sqrt(
            np.mean(deviations ** 2, axis=1)
        ).mean()
    )
