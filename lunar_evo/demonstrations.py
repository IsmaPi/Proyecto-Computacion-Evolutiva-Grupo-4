"""Validacion y persistencia de demostraciones humanas."""

from pathlib import Path
import tempfile

import numpy as np

from lunar_evo.network import OBS_DIM, N_ACTIONS

DATASET_FIELDS = (
    "observations",
    "actions",
    "episode_ids",
    "episode_seeds",
    "rewards",
    "terminated",
    "truncated",
)


def validate_demonstrations(data):
    """Comprueba la forma y los valores de un dataset de episodios."""
    missing = set(DATASET_FIELDS).difference(data)
    if missing:
        raise ValueError(
            f"Faltan campos en el dataset: {sorted(missing)}"
        )

    observations = np.asarray(data["observations"], dtype=np.float32)
    actions = np.asarray(data["actions"])
    episode_ids = np.asarray(data["episode_ids"])
    episode_seeds = np.asarray(data["episode_seeds"])
    rewards = np.asarray(data["rewards"], dtype=np.float32)
    terminated = np.asarray(data["terminated"], dtype=np.bool_)
    truncated = np.asarray(data["truncated"], dtype=np.bool_)

    n = len(observations)
    if n == 0 or observations.shape != (n, OBS_DIM):
        raise ValueError(
            f"observations debe tener forma (N, {OBS_DIM}) y no estar vacio."
        )

    arrays = {
        "actions": actions,
        "episode_ids": episode_ids,
        "episode_seeds": episode_seeds,
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
    }
    if any(array.ndim != 1 or len(array) != n for array in arrays.values()):
        raise ValueError("Todos los campos deben tener la misma longitud N.")

    if not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("actions debe contener enteros.")
    if np.any((actions < 0) | (actions >= N_ACTIONS)):
        raise ValueError(f"actions debe estar entre 0 y {N_ACTIONS - 1}.")
    for field, values in (
        ("episode_ids", episode_ids),
        ("episode_seeds", episode_seeds),
    ):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{field} debe contener enteros.")
        if np.any(values < 0):
            raise ValueError(f"{field} no puede contener valores negativos.")

    if not np.isfinite(observations).all() or not np.isfinite(rewards).all():
        raise ValueError("El dataset no puede contener NaN o infinitos.")

    episode_id_to_seed = {}
    for episode_id, seed in zip(episode_ids, episode_seeds):
        previous_seed = episode_id_to_seed.setdefault(
            int(episode_id),
            int(seed),
        )
        if previous_seed != seed:
            raise ValueError(
                f"El episodio {episode_id} tiene varias semillas."
            )

    return {
        "observations": observations,
        "actions": actions.astype(np.int64, copy=False),
        "episode_ids": episode_ids.astype(np.int64, copy=False),
        "episode_seeds": episode_seeds.astype(np.int64, copy=False),
        "rewards": rewards,
        "terminated": terminated,
        "truncated": truncated,
    }


def load_demonstrations(path):
    """Carga y valida un dataset `.npz` sin permitir objetos pickleados."""
    with np.load(Path(path), allow_pickle=False) as archive:
        data = {
            field: archive[field].copy()
            for field in DATASET_FIELDS
            if field in archive
        }
    return validate_demonstrations(data)


def save_demonstrations(path, data, overwrite=False):
    """Guarda un dataset validado en formato comprimido NumPy."""
    path = Path(path)
    checked = validate_demonstrations(data)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} ya existe; usa --append para agregar episodios."
        )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            np.savez_compressed(temp_file, **checked)
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
