"""Gramática de arquitecturas y análisis de profundidades."""

from math import inf

START = "<network>"

GRAMMAR = {
    "<network>": [
        ("Input(8)", "->", "<hidden>", "->", "Dense(4,linear)")
    ],
    "<hidden>": [
        ("<hidden>", "->", "<layer>"),
        ("<layer>",),
    ],
    "<layer>": [
        ("Dense(", "<neurons>", ",", "<activation>", ")")
    ],
    "<neurons>": [
        ("4",), ("8",), ("12",),
        ("16",), ("24",), ("32",),
    ],
    "<activation>": [
        ("relu",), ("tanh",),
    ],
}


def production_length(prod, L):
    """Profundidad mínima de una producción no vacía."""
    return 1 + max(L.get(symbol, 0) for symbol in prod)


def length_table(grammar):
    """Calcula la profundidad mínima de cada no terminal
    mediante un algoritmo de punto fijo.
    """
    for nt, productions in grammar.items():
        if not productions or any(not p for p in productions):
            raise ValueError(
                f"Producciones vacías o ausentes en {nt}"
            )

    L = {nt: inf for nt in grammar}

    changed = True

    while changed:
        changed = False

        for nt, productions in grammar.items():

            best = min(
                production_length(p, L)
                for p in productions
            )

            if best < L[nt]:
                L[nt] = best
                changed = True

    if any(value == inf for value in L.values()):
        raise ValueError(
            "La gramática contiene no terminales no productivos"
        )

    return {
        nt: int(value)
        for nt, value in L.items()
    }


LENGTHS = length_table(GRAMMAR)


def reachable_depths(grammar, max_depth, L=None):
    """Profundidades exactas alcanzables por cada no terminal."""
    if max_depth < 0:
        raise ValueError(
            "La profundidad máxima no puede ser negativa"
        )

    if L is None:
        L = length_table(grammar)

    reachable = {
        nt: set()
        for nt in grammar
    }

    for h in range(1, max_depth + 1):

        for nt, productions in grammar.items():

            for prod in productions:

                if production_length(prod, L) > h:
                    continue

                if any(
                    h - 1 in reachable.get(s, {0})
                    for s in prod
                ):
                    reachable[nt].add(h)
                    break

    return reachable
