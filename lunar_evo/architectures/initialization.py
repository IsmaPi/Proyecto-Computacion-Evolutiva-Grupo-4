"""Inicialización y regeneración de árboles guiadas por gramáticas."""

from .grammar import (
    GRAMMAR,
    START,
    length_table,
    production_length,
)
from .tree import Node, depth

# ============================================================
# Generación de profundidad acotada
# ============================================================


def grow(
    symbol,
    current_depth,
    target_depth,
    rng,
    grammar=GRAMMAR,
    L=None,
):
    """Genera un subárbol sin superar la profundidad objetivo."""
    if L is None:
        L = length_table(grammar)

    if current_depth + L.get(symbol, 0) > target_depth:
        raise ValueError(
            f"Profundidad insuficiente para {symbol}"
        )

    # Caso base: símbolo terminal.
    if symbol not in grammar:
        return Node(symbol)

    # Producciones compatibles con la profundidad máxima.
    options = [
        prod
        for prod in grammar[symbol]
        if current_depth + production_length(prod, L)
        <= target_depth
    ]

    prod = options[rng.integers(len(options))]

    children = [
        grow(
            s,
            current_depth + 1,
            target_depth,
            rng,
            grammar,
            L,
        )
        for s in prod
    ]

    return Node(symbol, children)


# ============================================================
# Métodos de inicialización
# ============================================================


def gbim_bounded(
    rng,
    max_depth,
    grammar=GRAMMAR,
    L=None,
    start=START,
):
    """Inicialización con un límite fijo de profundidad."""
    return grow(
        start,
        0,
        max_depth,
        rng,
        grammar,
        L,
    )


def gbim(
    rng,
    max_depth,
    grammar=GRAMMAR,
    L=None,
    start=START,
):
    """Inicialización GBIM sin sesgo hacia árboles poco profundos.

    Elige una profundidad objetivo p al azar en [L(axioma), max_depth] y deriva
    hasta que el árbol mide exactamente p. Así cada profundidad (con la gramática
    del proyecto, cada número de capas) sale con la misma probabilidad.
    """
    if L is None:
        L = length_table(grammar)

    if max_depth < L[start]:
        raise ValueError(
            f"Profundidad máxima insuficiente para {start}"
        )

    target = rng.integers(L[start], max_depth + 1)

    while True:

        tree = grow(start, 0, target, rng, grammar, L)

        if depth(tree) == target:
            return tree
