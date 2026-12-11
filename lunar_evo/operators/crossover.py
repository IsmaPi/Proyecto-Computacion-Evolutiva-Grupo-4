"""Operadores de cruce para individuos con codificación real."""

import numpy as np

# ============================================================
# Operadores de cruce
# ============================================================


def uniform_crossover(parents, rng, _cfg):
    """Cruce uniforme mediante máscaras complementarias."""
    a, b = parents

    mask = rng.random(a.shape) < 0.5

    return np.where(mask, a, b), np.where(mask, b, a)


def arithmetic_crossover(parents, rng, _cfg):
    """Cruce aritmético mediante combinación convexa."""
    a, b = parents

    lam = rng.random()

    child1 = lam * a + (1 - lam) * b
    child2 = (1 - lam) * a + lam * b

    return child1, child2


def blx_crossover(parents, rng, _cfg):
    """Cruce BLX-alpha con descendientes simétricos."""
    a, b = parents
    alpha = _cfg["blx_alpha"]

    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    d = hi - lo

    child1 = rng.uniform(
        lo - alpha * d,
        hi + alpha * d,
    )

    child2 = lo + hi - child1

    return child1, child2


def morphological_crossover(parents, rng, _cfg):
    """Cruce morfológico multiprogenitor (MMX).

    Adapta el intervalo de cruce de cada gen según
    su diversidad entre los progenitores.
    """
    clip = _cfg["weight_clip"]

    # Normalización a [0, 1].
    G = (np.asarray(parents) + clip) / (2 * clip)

    # Extremos y diversidad de cada gen.
    lo = G.min(axis=0)
    hi = G.max(axis=0)
    diversity = hi - lo

    # Ajuste del intervalo de cruce. mmx_explore escala solo la parte
    # negativa de phi (la que amplía el intervalo): < 1 explora menos.
    adjustment = _phi(diversity)
    adjustment = np.where(adjustment < 0, _cfg["mmx_explore"] * adjustment, adjustment)

    low = lo + adjustment
    high = hi - adjustment

    # Descendientes simétricos respecto al centro.
    child1 = rng.uniform(
        np.minimum(low, high),
        np.maximum(low, high),
    )

    child2 = lo + hi - child1

    # Recuperación de la escala original.
    child1 = np.clip(child1, 0.0, 1.0) * 2 * clip - clip
    child2 = np.clip(child2, 0.0, 1.0) * 2 * clip - clip

    return child1, child2


# ============================================================
# Funciones auxiliares
# ============================================================


def _phi(g, a=-0.001, b=-0.133, c=0.54, d=0.226):
    """Función de exploración/explotación del MMX.

    Negativa para genes convergentes: amplía el intervalo.
    Positiva para genes dispersos: reduce el intervalo.
    """
    g = np.asarray(g, dtype=float)

    return np.where(
        g <= c,
        a + (b - a) * g / c,
        d * (g - c) / (1 - c),
    )


# ============================================================
# Registro de operadores
# ============================================================


CROSSOVER_OPERATORS = {
    "none": {
        "operator": None,
        "n_parents": 2,
    },
    "uniform": {
        "operator": uniform_crossover,
        "n_parents": 2,
    },
    "arithmetic": {
        "operator": arithmetic_crossover,
        "n_parents": 2,
    },
    "blx": {
        "operator": blx_crossover,
        "n_parents": 2,
    },
    "morphological": {
        "operator": morphological_crossover,
        "n_parents": "mmx_parents",
    },
}


# ============================================================
# Interfaz pública
# ============================================================


def _get_operator(cfg):
    """Obtiene el operador de cruce configurado."""
    kind = cfg["crossover"]

    if kind not in CROSSOVER_OPERATORS:
        raise ValueError(f"Cruce desconocido: {kind}")

    return CROSSOVER_OPERATORS[kind]


def get_n_parents(cfg):
    """Devuelve el número de progenitores requeridos."""
    spec = _get_operator(cfg)
    n = spec["n_parents"]

    # Algunos operadores tienen un número configurable.
    if isinstance(n, str):
        n = cfg[n]

    if n < 2:
        raise ValueError(
            "El número de progenitores debe ser al menos 2."
        )

    if cfg["crossover"] == "morphological" and n % 2 == 0:
        raise ValueError(
            "El cruce morfológico requiere un número "
            "impar de progenitores."
        )

    return n


def crossover(parents, rng, cfg):
    """Aplica el operador de cruce configurado.

    Devuelve siempre dos descendientes. Si no se realiza
    el cruce, devuelve copias de los dos primeros
    progenitores.
    """
    spec = _get_operator(cfg)
    operator = spec["operator"]

    expected = get_n_parents(cfg)

    if len(parents) != expected:
        raise ValueError(
            f"Se esperaban {expected} progenitores, "
            f"pero se recibieron {len(parents)}."
        )

    if operator is None or rng.random() >= cfg["p_crossover"]:
        return parents[0].copy(), parents[1].copy()

    return operator(parents, rng, cfg)
