"""Operadores genéticos."""

from .crossover import crossover, get_n_parents
from .mutation import mutate
from .selection import tournament

__all__ = [
    "tournament",
    "crossover",
    "get_n_parents",
    "mutate",
]
