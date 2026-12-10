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
