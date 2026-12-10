"""Conjuntos disjuntos de semillas para entrenamiento, seleccion y test."""

import json
from operator import index
from pathlib import Path

import numpy as np

ROBUSTNESS_SCENARIOS_FILE = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "robustness_scenarios.json"
)

PARTITION_SIZE = 5_000
SEED_OFFSET = 1_000_000

_POOL = np.random.default_rng([20260101, 0]).choice(
    1_000_000,
    size=2 * PARTITION_SIZE,
    replace=False,
)


def _scenarios(n, offset):
    n = index(n)

    if not 1 <= n <= PARTITION_SIZE:
        raise ValueError(
            f"n debe estar entre 1 y {PARTITION_SIZE}."
        )

    return [
        int(s) + SEED_OFFSET
        for s in _POOL[offset:offset + n]
    ]


def fitness_scenarios(n):
    """Semillas utilizadas por el AG de pesos."""
    return _scenarios(n, 0)


def selection_scenarios(n):
    """Semillas utilizadas para seleccionar arquitecturas."""
    return _scenarios(n, PARTITION_SIZE)


def robustness_scenarios():
    """100 semillas independientes, reservadas para el test final."""
    seeds = json.loads(
        ROBUSTNESS_SCENARIOS_FILE.read_text(encoding="utf-8")
    )["seeds"]

    if not isinstance(seeds, list) or len(seeds) != 100:
        raise ValueError(
            "Se esperaban 100 semillas de robustez."
        )

    if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in seeds):
        raise ValueError(
            "Las semillas deben ser enteros no negativos."
        )

    if len(set(seeds)) != len(seeds):
        raise ValueError(
            "Hay semillas de robustez duplicadas."
        )

    if set(seeds).intersection(_POOL + SEED_OFFSET):
        raise ValueError(
            "Las semillas de robustez se solapan "
            "con el pool de evolucion."
        )

    return seeds
