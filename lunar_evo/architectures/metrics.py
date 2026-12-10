"""Métricas de diversidad y complejidad arquitectónica."""

from .decoder import architecture_key, decode


def architecture_diversity(population):
    """Proporción de arquitecturas únicas en la población."""
    if len(population) == 0:
        return 0.0

    unique = {
        architecture_key(tree)
        for tree in population
    }

    return len(unique) / len(population)


def count_parameters(tree):
    """Número de pesos y sesgos de una red de capas densas."""
    sizes = [8] + [
        n for n, _ in decode(tree)
    ] + [4]

    return sum(
        (n_in + 1) * n_out
        for n_in, n_out in zip(sizes, sizes[1:])
    )
