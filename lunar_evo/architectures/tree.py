"""Representación y operaciones básicas de árboles de derivación."""

from .grammar import GRAMMAR


class Node:
    """Nodo de un árbol de derivación."""

    __slots__ = ("symbol", "children")

    def __init__(self, symbol, children=None):
        self.symbol = symbol
        self.children = (
            list(children)
            if children is not None
            else []
        )

    def copy(self):
        """Realiza una copia profunda del árbol."""
        return Node(
            self.symbol,
            [child.copy() for child in self.children],
        )


def walk(tree, current_depth=0, parent=None, index=None):
    """Recorrido en preorden.

    Devuelve:
        (padre, índice, nodo, profundidad)
    """
    yield parent, index, tree, current_depth

    for i, child in enumerate(tree.children):
        yield from walk(
            child,
            current_depth + 1,
            tree,
            i,
        )


def depth(tree):
    """Profundidad máxima contando aristas desde la raíz."""
    return max(
        d for _, _, _, d in walk(tree)
    )


def word(tree):
    """Terminales del árbol de izquierda a derecha."""
    return [
        node.symbol
        for _, _, node, _ in walk(tree)
        if not node.children
    ]


def nonterminal_nodes(
    tree,
    grammar=None,
    include_root=False,
):
    """Nodos no terminales candidatos a operadores genéticos."""
    if grammar is None:
        grammar = GRAMMAR

    return [
        item
        for item in walk(tree)
        if item[2].symbol in grammar
        and (include_root or item[0] is not None)
    ]


def is_valid(tree, grammar=None):
    """Comprueba que cada nodo respeta una producción
    de la gramática.
    """
    if grammar is None:
        grammar = GRAMMAR

    if tree.symbol not in grammar:
        return not tree.children

    production = tuple(
        child.symbol
        for child in tree.children
    )

    return (
        production in grammar[tree.symbol]
        and all(
            is_valid(child, grammar)
            for child in tree.children
        )
    )
