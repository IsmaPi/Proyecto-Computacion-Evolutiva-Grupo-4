"""Evaluacion, cache y presupuesto del nivel arquitectonico."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lunar_evo.algorithms.ga_weights import run_ga
from lunar_evo.architectures import architecture_key
from lunar_evo.network import describe, n_params

from .environment import episode_results
from .evaluator import Evaluator
from .scenarios import selection_scenarios

# ============================================================
# Evaluación individual de arquitecturas
# ============================================================


def evaluate_architecture(hidden, cfg, seed):
    """Entrena los pesos y evalúa la mejor red en selección."""

    inner = {
        **cfg,
        "hidden": hidden,
        "budget_episodes": cfg["inner_budget"],
    }

    scenarios = selection_scenarios(
        cfg["n_selection_scenarios"]
    )

    with Evaluator(inner) as ev:

        # Optimización interna de pesos.
        run_ga(
            inner,
            ev,
            np.random.default_rng(seed),
        )

        if ev.best_weights is None:
            raise RuntimeError(
                "El AG interno no ha evaluado ningun individuo."
            )

        # Evaluación en escenarios desconocidos para el AG, siempre con la
        # recompensa original (el entorno del AG puede llevar reward shaping).
        results = episode_results(
            ev.best_weights,
            inner,
            scenarios,
            env=None if inner.get("reward_shaping", False) else ev.env,
        )

        returns, steps = zip(*results)

        if not np.isfinite(returns).all():
            raise ValueError(
                "Retornos de seleccion no finitos."
            )

        return {

            # Arquitectura.
            "architecture": describe(hidden),
            "hidden": hidden,
            "n_params": n_params(hidden),

            # Rendimiento.
            "fitness": float(ev.best_fitness),
            "selection": float(np.mean(returns)),
            "selection_std": float(np.std(returns)),
            "selection_returns": list(returns),

            # Coste.
            "episodes": ev.episodes + len(scenarios),
            "train_episodes": ev.episodes,
            "selection_episodes": len(scenarios),
            "train_env_steps": ev.env_steps,
            "selection_env_steps": sum(steps),

            # Optimización interna.
            "stop_reason": ev.stop_reason,
            "train_generations": len(ev.generations),

            "curve": [
                [g["episodes"], g["best"]]
                for g in ev.generations
            ],

            # Reproducibilidad.
            "inner_seed": int(seed),
            "weights": ev.best_weights.tolist(),
        }


# ============================================================
# Función objetivo
# ============================================================


def arch_score(entry, alpha):
    """Retorno de selección penalizado por complejidad."""

    if not 0 <= alpha <= 1:
        raise ValueError(
            "arch_alpha debe pertenecer a [0, 1]."
        )

    return float(
        alpha * entry["selection"]
        - (1 - alpha) * entry["n_params"]
    )


# ============================================================
# Evaluador arquitectónico
# ============================================================


class ArchitectureEvaluator:
    """Evalúa arquitecturas nuevas y reutiliza las entrenadas."""

    def __init__(self, cfg, rng):

        self.cfg = cfg
        self.rng = rng

        # Presupuesto global.
        self.budget = cfg["budget_episodes"]

        # Coste máximo de una evaluación.
        self.max_cost = (
            cfg["inner_budget"]
            + cfg["n_selection_scenarios"]
        )

        # Contadores.
        self.episodes = 0
        self.train_episodes = 0
        self.selection_episodes = 0

        self.train_env_steps = 0
        self.selection_env_steps = 0

        # Caché e historial.
        self.cache = {}
        self.history = []

        # Mejor arquitectura.
        self.best_entry = None

        # Paralelización.
        self.n_workers = cfg["n_workers"]
        self.pool = None

    # ========================================================
    # Gestión de recursos
    # ========================================================

    def __enter__(self):

        if self.n_workers > 1:

            self.pool = ProcessPoolExecutor(
                max_workers=self.n_workers
            )

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):

        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    # ========================================================
    # Presupuesto
    # ========================================================

    @property
    def remaining_budget(self):
        return self.budget - self.episodes

    @property
    def env_steps(self):
        return (
            self.train_env_steps
            + self.selection_env_steps
        )

    def can_evaluate(self, n_architectures=1):
        """Reserva el coste máximo de un lote completo."""
        return (
            n_architectures * self.max_cost
            <= self.remaining_budget
        )

    # ========================================================
    # Caché
    # ========================================================

    def _find_new_architectures(self, keys):
        """Elimina duplicados conservando el orden de aparición."""

        return list(dict.fromkeys(
            key
            for key in keys
            if key not in self.cache
        ))

    # ========================================================
    # Evaluación paralela
    # ========================================================

    def _evaluate_batch(self, keys):
        """Entrena las arquitecturas nuevas."""

        hiddens = [
            [list(layer) for layer in key]
            for key in keys
        ]

        seeds = [
            int(self.rng.integers(2**31))
            for _ in keys
        ]

        configs = [self.cfg] * len(keys)

        mapper = (
            self.pool.map
            if self.pool is not None
            else map
        )

        return mapper(
            evaluate_architecture,
            hiddens,
            configs,
            seeds,
        )

    # ========================================================
    # Registro
    # ========================================================

    def _register(self, key, entry, generation):
        """Registra una arquitectura recién evaluada."""

        self.episodes += entry["episodes"]

        self.train_episodes += entry["train_episodes"]

        self.selection_episodes += (
            entry["selection_episodes"]
        )

        self.train_env_steps += entry["train_env_steps"]

        self.selection_env_steps += (
            entry["selection_env_steps"]
        )

        entry.update(
            score=arch_score(
                entry,
                self.cfg["arch_alpha"],
            ),
            generation=generation,
            episodes_cum=self.episodes,
        )

        self.cache[key] = entry
        self.history.append(entry)

        if (
            self.best_entry is None
            or entry["score"] > self.best_entry["score"]
        ):
            self.best_entry = entry

    # ========================================================
    # Interfaz pública
    # ========================================================

    def evaluate(self, trees, generation):
        """Devuelve los scores en el orden de los árboles.

        Las arquitecturas previamente evaluadas se recuperan
        de la caché.

        Devuelve None si no queda presupuesto para completar
        el lote de arquitecturas nuevas.
        """

        keys = [
            architecture_key(tree)
            for tree in trees
        ]

        new_keys = self._find_new_architectures(keys)

        # Reserva conservadora de presupuesto.
        if not self.can_evaluate(len(new_keys)):
            return None

        # Entrenamiento de arquitecturas nuevas.
        if new_keys:

            entries = self._evaluate_batch(new_keys)

            for key, entry in zip(new_keys, entries):

                self._register(
                    key,
                    entry,
                    generation,
                )

        # Recuperación de resultados en el orden original.
        return [
            self.cache[key]["score"]
            for key in keys
        ]
