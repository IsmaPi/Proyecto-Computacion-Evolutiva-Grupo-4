"""Operadores de mutación sobre árboles de derivación."""

from .grammar import GRAMMAR, length_table
from .initialization import grow
from .tree import depth, nonterminal_nodes, word


def gbm_mutation(
    tree,
    rng,
    max_depth,
    grammar=GRAMMAR,
    L=None,
    ensure_change=False,
    tries=10,
):
    """Mutación basada en gramáticas (GBM).

    Selecciona un nodo no terminal y regenera su subárbol
    sin superar la profundidad máxima.

    Parámetros:
        ensure_change:
            Activa reintentos para obtener una palabra diferente.

        tries:
            Número máximo de intentos cuando ensure_change=True.

    Si no se consigue una modificación, devuelve una copia
    del progenitor.
    """
    if depth(tree) > max_depth:
        raise ValueError(
            "El individuo supera la profundidad máxima"
        )

    if ensure_change and tries < 1:
        raise ValueError("tries debe ser positivo")

    if L is None:
        L = length_table(grammar)

    original = word(tree)

    attempts = tries if ensure_change else 1

    for _ in range(attempts):

        mutated = tree.copy()

        candidates = nonterminal_nodes(
            mutated,
            grammar,
        )

        if not candidates:
            return mutated

        # Selección aleatoria del nodo de mutación.
        parent, index, node, d = candidates[
            rng.integers(len(candidates))
        ]

        # Profundidad máxima del nuevo subárbol.
        target = rng.integers(
            d + L[node.symbol],
            max_depth + 1,
        )

        # Regeneración del subárbol.
        parent.children[index] = grow(
            node.symbol,
            d,
            target,
            rng,
            grammar,
            L,
        )

        # Comprobación opcional del cambio efectivo.
        if not ensure_change or word(mutated) != original:
            return mutated

    return tree.copy()
