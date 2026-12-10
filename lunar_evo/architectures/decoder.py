"""Conversión de árboles a arquitecturas neuronales."""

from .grammar import GRAMMAR, START
from .tree import is_valid, walk, word


def text(tree):
    """Representación legible de la arquitectura."""
    return (
        " ".join(word(tree))
        .replace("( ", "(")
        .replace(" , ", ",")
        .replace(" )", ")")
    )


def decode(tree):
    """Devuelve las capas ocultas de la arquitectura.

    Formato:
        [
            [neuronas, activación],
            ...
        ]
    """
    if tree.symbol != START or not is_valid(tree, GRAMMAR):
        raise ValueError(
            "El árbol no representa una arquitectura válida"
        )

    layers = []

    for _, _, node, _ in walk(tree):

        if node.symbol != "<layer>":
            continue

        neurons = int(
            node.children[1].children[0].symbol
        )

        activation = (
            node.children[3].children[0].symbol
        )

        layers.append([neurons, activation])

    return layers


def architecture_key(tree):
    """Identificador inmutable de la arquitectura decodificada."""
    return tuple(
        tuple(layer)
        for layer in decode(tree)
    )
