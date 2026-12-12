"""Evaluacion y presupuesto del AG de pesos."""

import time
from operator import index

import numpy as np

from lunar_evo.network import Policy

from .environment import make_env, run_episode
from .metrics import population_diversity
from .scenarios import PARTITION_SIZE, fitness_scenarios


class Evaluator:
    """Evalua pesos de una arquitectura fija en escenarios de fitness."""

    def __init__(self, cfg):

        self.cfg = cfg

        # Escenarios y presupuesto.
        self.scenarios = fitness_scenarios(
            cfg["n_scenarios"]
        )

        self.budget = index(cfg["budget_episodes"])

        if self.budget < len(self.scenarios):
            raise ValueError(
                "El presupuesto no permite evaluar un individuo."
            )

        # recompensa original salvo reward_shaping=True (solo para el fitness)
        self.env = make_env(cfg, shaping=cfg.get("reward_shaping", False))

        # Contadores.
        self.episodes = 0
        self.env_steps = 0

        # Mejor individuo.
        self.best_fitness = -np.inf
        self.best_weights = None
        self.best_returns = None
        self.best_found_at_episode = None

        # Historial.
        self.evaluations = []
        self.evaluation_details = []
        self.generations = []
        self.improvements = []

        # Estado de la ejecución.
        self.stop_reason = "budget"
        self.start_time = time.perf_counter()
        self._closed = False

    # ========================================================
    # Gestión de recursos
    # ========================================================

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        if not self._closed:
            self.env.close()
            self._closed = True

    # ========================================================
    # Presupuesto
    # ========================================================

    def can_evaluate(self, n=1):
        """Comprueba si queda presupuesto para evaluar ``n`` individuos más."""
        return (
            not self._closed
            and self.episodes + n * len(self.scenarios) <= self.budget
        )

    # ========================================================
    # Partidas nuevas en cada generación (fitness_resample)
    # ========================================================

    def resample_scenarios(self, rng):
        """Cambia las partidas de fitness por ``n_scenarios`` sacadas al azar de las
        5000 reservadas para fitness. El AG lo llama al empezar cada generación."""
        pool = fitness_scenarios(PARTITION_SIZE)
        idx = rng.choice(PARTITION_SIZE, size=self.cfg["n_scenarios"], replace=False)
        self.scenarios = [pool[i] for i in idx]

    def keep_best(self, weights, fitness):
        """Fija el mejor individuo a mano. Con partidas que cambian, el máximo histórico
        premia al que tuvo partidas fáciles; el AG guarda el mejor de la última
        generación."""
        self.best_fitness = float(fitness)
        self.best_weights = np.array(weights, dtype=np.float64, copy=True)
        self.best_found_at_episode = self.episodes

    # ========================================================
    # Evaluación
    # ========================================================

    def evaluate(self, weights):
        """Fitness medio; consume un episodio por escenario."""

        if not self.can_evaluate():
            raise RuntimeError(
                "Evaluador cerrado o presupuesto agotado."
            )

        policy = Policy(
            weights,
            self.cfg["hidden"],
        )

        returns = []

        for seed in self.scenarios:

            ret, steps = run_episode(
                self.env,
                policy,
                seed,
            )

            self.episodes += 1
            self.env_steps += steps

            returns.append(ret)

        fitness = float(np.mean(returns))

        if (
            not np.isfinite(returns).all()
            or not np.isfinite(fitness)
        ):
            raise ValueError(
                "Retornos de evaluacion no finitos."
            )

        # Conserva el formato de los scripts de análisis.
        self.evaluations.append([
            self.episodes,
            fitness,
        ])

        # Información adicional opcional.
        if self.cfg.get("save_evaluation_details", False):

            self.evaluation_details.append({
                "episodes": self.episodes,
                "fitness": fitness,
                "std": float(np.std(returns)),
                "min": float(np.min(returns)),
                "max": float(np.max(returns)),
                "returns": returns.copy(),
            })

        # Actualización del mejor individuo.
        if fitness > self.best_fitness:

            self.best_fitness = fitness

            self.best_weights = np.array(
                weights,
                dtype=np.float64,
                copy=True,
            )

            self.best_returns = returns.copy()

            self.best_found_at_episode = self.episodes

            self.improvements.append([
                self.episodes,
                fitness,
                self.best_weights.tolist()
                if self.cfg.get("save_improvement_weights", True)
                else None,
            ])

        return fitness

    # ========================================================
    # Estadísticas
    # ========================================================

    def log_generation(self, population, fitness):
        """Registra estadísticas de una población."""

        pop = np.asarray(population)
        fit = np.asarray(fitness)

        if (
            fit.ndim != 1
            or len(fit) == 0
            or len(pop) != len(fit)
        ):
            raise ValueError(
                "Poblacion y fitness deben tener "
                "el mismo tamano positivo."
            )

        self.generations.append({

            # Identificación.
            "generation": len(self.generations),
            "size": len(fit),

            # Coste.
            "episodes": self.episodes,
            "env_steps": self.env_steps,
            "wall_time_s": round(self.elapsed(), 2),

            # Fitness.
            "best": float(fit.max()),
            "best_so_far": float(self.best_fitness),
            "median": float(np.median(fit)),
            "mean": float(fit.mean()),
            "worst": float(fit.min()),
            "std": float(fit.std()),

            # Diversidad.
            "diversity": population_diversity(pop),
        })

    def elapsed(self):
        """Tiempo transcurrido desde la creación."""
        return time.perf_counter() - self.start_time

    # ========================================================
    # Resultados
    # ========================================================

    def result(self):
        """Resumen serializable como JSON."""

        return {

            # Coste.
            "episodes_used": self.episodes,
            "env_steps": self.env_steps,
            "wall_time_s": round(self.elapsed(), 2),

            # Mejor individuo.
            "best_fitness": (
                self.best_fitness
                if self.best_weights is not None
                else None
            ),

            "best_found_at_episode": (
                self.best_found_at_episode
            ),

            "best_weights": (
                self.best_weights.tolist()
                if self.best_weights is not None
                else None
            ),

            "best_returns": self.best_returns,

            # Terminación.
            "stop_reason": self.stop_reason,

            # Reproducibilidad.
            "fitness_scenarios": self.scenarios.copy(),

            # Historial.
            "evaluations": self.evaluations,
            "evaluation_details": self.evaluation_details,
            "generations": self.generations,
            "improvements": self.improvements,
        }
