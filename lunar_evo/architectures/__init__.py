"""Programación genética guiada por gramáticas para arquitecturas."""

from .crossover import whigham_crossover
from .decoder import (
    architecture_key,
    decode,
    text,
)
from .grammar import (
    GRAMMAR,
    LENGTHS,
    START,
    length_table,
    production_length,
    reachable_depths,
)
from .initialization import (
    gbim,
    gbim_bounded,
    grow,
)
from .metrics import (
    architecture_diversity,
    count_parameters,
)
from .mutation import gbm_mutation
from .tree import (
    Node,
    depth,
    is_valid,
    nonterminal_nodes,
    walk,
    word,
)

__all__ = [
    "START",
    "GRAMMAR",
    "LENGTHS",
    "length_table",
    "production_length",
    "reachable_depths",
    "Node",
    "walk",
    "depth",
    "word",
    "nonterminal_nodes",
    "is_valid",
    "grow",
    "gbim",
    "gbim_bounded",
    "whigham_crossover",
    "gbm_mutation",
    "text",
    "decode",
    "architecture_key",
    "architecture_diversity",
    "count_parameters",
]
