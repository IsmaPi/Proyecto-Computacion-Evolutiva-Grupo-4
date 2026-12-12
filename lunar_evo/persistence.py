"""Persistencia de politicas entrenadas."""

import json
from pathlib import Path
import tempfile

import numpy as np

from lunar_evo.network import n_params


def save_policy(path, weights, hidden, metadata=None):
    """Guarda pesos, arquitectura y metadatos en un `.npz`."""
    path = Path(path)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or len(weights) != n_params(hidden):
        raise ValueError("Los pesos no corresponden a la arquitectura.")
    if not np.isfinite(weights).all():
        raise ValueError("Los pesos deben ser finitos.")

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_json = json.dumps(metadata or {}, allow_nan=False)
    hidden_json = json.dumps(hidden, allow_nan=False)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            np.savez_compressed(
                temp_file,
                weights=weights,
                hidden=np.asarray(hidden_json),
                metadata=np.asarray(metadata_json),
            )
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_policy(path):
    """Carga y valida una politica persistida."""
    with np.load(Path(path), allow_pickle=False) as archive:
        required = {"weights", "hidden", "metadata"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"Faltan campos en el modelo: {sorted(missing)}"
            )
        weights = archive["weights"].astype(np.float64, copy=True)
        hidden = json.loads(str(archive["hidden"].item()))
        metadata = json.loads(str(archive["metadata"].item()))

    if not isinstance(hidden, list) or not isinstance(metadata, dict):
        raise ValueError("Formato de arquitectura o metadatos no valido.")
    if any(
        not isinstance(layer, list)
        or len(layer) != 2
        or not isinstance(layer[0], int)
        or layer[0] < 1
        or layer[1] not in {"relu", "tanh"}
        for layer in hidden
    ):
        raise ValueError("La arquitectura guardada no es valida.")
    if weights.ndim != 1 or len(weights) != n_params(hidden):
        raise ValueError("El numero de pesos no coincide con la arquitectura.")
    if not np.isfinite(weights).all():
        raise ValueError("El modelo contiene pesos no finitos.")

    return weights, hidden, metadata
