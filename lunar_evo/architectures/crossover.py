"""Operadores de cruce sobre árboles de derivación."""

from .grammar import GRAMMAR
from .tree import depth, nonterminal_nodes


def whigham_crossover(
    a,
    b,
    rng,
    max_depth,
    tries=10,
    grammar=GRAMMAR,
):
    """Cruce de Whigham (WX).

    Intercambia subárboles que tienen el mismo símbolo
    no terminal.

    Si los descendientes superan la profundidad máxima,
    se intenta nuevamente. Si no se consigue un cruce
    válido, se devuelven copias de los progenitores.
    """
    if max(depth(a), depth(b)) > max_depth:
        raise ValueError(
            "Los progenitores superan la profundidad máxima"
        )

    for _ in range(tries):

        child1 = a.copy()
        child2 = b.copy()

        nodes1 = nonterminal_nodes(child1, grammar)
        nodes2 = nonterminal_nodes(child2, grammar)

        # Símbolos no terminales del segundo progenitor.
        symbols2 = {
            item[2].symbol
            for item in nodes2
        }

        # Nodos compatibles del primer progenitor.
        compatible1 = [
            item
            for item in nodes1
            if item[2].symbol in symbols2
        ]

        if not compatible1:
            break

        # Selección del punto de cruce del primer progenitor.
        p1, i1, n1, _ = compatible1[
            rng.integers(len(compatible1))
        ]

        # Puntos de cruce compatibles del segundo progenitor.
        compatible2 = [
            item
            for item in nodes2
            if item[2].symbol == n1.symbol
        ]

        p2, i2, n2, _ = compatible2[
            rng.integers(len(compatible2))
        ]

        # Intercambio de subárboles.
        p1.children[i1], p2.children[i2] = n2, n1

        # Control de profundidad.
        if (
            depth(child1) <= max_depth
            and depth(child2) <= max_depth
        ):
            return child1, child2

    return a.copy(), b.copy()
