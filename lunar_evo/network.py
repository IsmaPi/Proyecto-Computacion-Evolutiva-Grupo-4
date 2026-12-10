"""Red neuronal (MLP) que controla la nave, y su codificación como vector de reales.

La arquitectura son las capas ocultas, cada una con su número de neuronas y su activación:
``hidden = [[16, "tanh"], [8, "relu"]]`` es la red 8 -> 16 (tanh) -> 8 (relu) -> 4 (lineal).

Los pesos de una red son un vector plano: capa a capa, primero la matriz ``W`` (forma
``(n_in, n_out)``, aplanada fila a fila) y después el sesgo ``b``.
Ejemplo: 8-16-4 tiene 8*16 + 16 + 16*4 + 4 = 212 pesos.
"""

import numpy as np

OBS_DIM = 8
N_ACTIONS = 4


def layer_sizes(hidden):
    """Devuelve el tamaño de entrada, las capas ocultas y la salida."""
    return [OBS_DIM, *[n for n, _ in hidden], N_ACTIONS]


def n_params(hidden):
    """Número de pesos y sesgos de la red."""
    sizes = layer_sizes(hidden)
    return sum(n_in * n_out + n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))


def describe(hidden):
    """Texto de la arquitectura, con la misma notación que la gramática."""
    layers = " -> ".join(f"Dense({n},{act})" for n, act in hidden)
    return f"Input(8) -> {layers} -> Dense(4,linear)"


def init_weights(hidden, rng):
    """Inicialización Glorot: W ~ U(-a, a) con a = sqrt(6 / (n_in + n_out)); sesgos a 0."""
    sizes = layer_sizes(hidden)
    parts = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        a = np.sqrt(6.0 / (n_in + n_out))
        parts.append(rng.uniform(-a, a, size=(n_in, n_out)).ravel())
        parts.append(np.zeros(n_out))
    return np.concatenate(parts)


def unflatten(weights, hidden):
    """Vector plano -> lista de ``(W, b)`` por capa."""
    sizes = layer_sizes(hidden)
    if len(weights) != n_params(hidden):
        raise ValueError(f"{len(weights)} pesos no encajan en {describe(hidden)}")
    layers, i = [], 0
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        w = weights[i : i + n_in * n_out].reshape(n_in, n_out)
        i += n_in * n_out
        b = weights[i : i + n_out]
        i += n_out
        layers.append((w, b))
    return layers


ACTIVATIONS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.0)}


class Policy:
    """Política determinista: acción = argmax de la salida de la red."""

    def __init__(self, weights, hidden):
        self.layers = unflatten(np.asarray(weights, dtype=np.float64), hidden)
        self.acts = [ACTIVATIONS[act] for _, act in hidden]

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.acts):
                x = self.acts[i](x)
        return int(np.argmax(x))
