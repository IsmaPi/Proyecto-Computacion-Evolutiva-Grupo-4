"""Operadores de mutación para individuos con codificación real."""

import numpy as np


def gaussian_mutation(w, rate, sigma, rng, clip):
    """Mutación gaussiana independiente por gen.

    Cada gen se modifica con probabilidad rate, añadiendo
    ruido procedente de una distribución N(0, sigma²).

    Los valores resultantes se limitan a [-clip, clip].
    """
    mask = rng.random(w.shape) < rate

    noise = rng.normal(
        0.0, 1.0, size=w.shape
    ) * sigma

    mutated = np.where(mask, w + noise, w)

    return np.clip(mutated, -clip, clip)


def mutate(w, rng, cfg):
    """Aplica el operador de mutación."""
    return gaussian_mutation(
        w=w,
        rate=cfg["mutation_rate"],
        sigma=cfg["mutation_sigma"],
        rng=rng,
        clip=cfg["weight_clip"],
    )
