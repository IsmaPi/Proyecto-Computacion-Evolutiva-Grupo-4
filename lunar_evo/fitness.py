"""Evaluación de redes en LunarLander y contabilidad del presupuesto.

Un "escenario" es la semilla con la que se reinicia el entorno: fija el terreno y el
empujón inicial de la nave. Hay tres grupos de escenarios, que nunca se solapan:

* **fitness** (``n_scenarios``, 5): el AG de pesos optimiza el retorno medio en ellos.
* **selección** (``n_selection_scenarios``, 10): partidas que el AG de pesos no ve. Con
  ellas se puntúa una arquitectura (¿su mejor red generaliza?).
* **robustez** (100, ``configs/robustness_scenarios.json``): solo al final del proyecto.

``Evaluator`` es el objeto con el que hablan los AG de pesos: evalúa, lleva la cuenta del
presupuesto (en episodios) y guarda el mejor individuo y el historial.
"""

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from lunar_evo.network import Policy

ROBUSTNESS_SCENARIOS_FILE = Path(__file__).parent.parent / "configs" / "robustness_scenarios.json"

_POOL = np.random.default_rng([20260101, 0]).choice(1_000_000, size=10_000, replace=False)


def fitness_scenarios(n):
    """Escenarios de fitness (los 5 primeros: 1337172, 1916494, 1595699, 1137598, 1868009)."""
    return [int(s) + 1_000_000 for s in _POOL[:n]]


def selection_scenarios(n):
    """Escenarios de selección de arquitecturas (disjuntos de los de fitness)."""
    return [int(s) + 1_000_000 for s in _POOL[5000 : 5000 + n]]


def robustness_scenarios():
    """100 escenarios que el AG nunca ve. Solo para la evaluación final (analysis.robustness)."""
    return json.loads(ROBUSTNESS_SCENARIOS_FILE.read_text())["seeds"]


def make_env(cfg):
    """Crea un entorno LunarLander con la configuración dada."""
    return gym.make(
        "LunarLander-v3",
        continuous=False,
        enable_wind=cfg["enable_wind"],
        max_episode_steps=cfg["max_episode_steps"],
    )


def run_episode(env, policy, seed):
    """Juega una partida completa. Devuelve (retorno, pasos)."""
    obs, _ = env.reset(seed=int(seed))
    total, steps, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        total += float(reward)
        steps += 1
        done = terminated or truncated
    return total, steps


def episode_returns(weights, cfg, scenarios, env=None):
    """Retorno de la red ``cfg["hidden"]`` en cada escenario (fuera del presupuesto)."""
    env = env or make_env(cfg)
    policy = Policy(weights, cfg["hidden"])
    return [run_episode(env, policy, s)[0] for s in scenarios]


class Evaluator:
    """Evalúa pesos de la red ``cfg["hidden"]`` con un presupuesto de ``budget_episodes``."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.env = make_env(cfg)
        self.scenarios = fitness_scenarios(cfg["n_scenarios"])
        self.budget = cfg["budget_episodes"]
        self.episodes = 0  # episodios consumidos
        self.env_steps = 0
        self.best_fitness = -np.inf
        self.best_weights = None
        self.best_found_at_episode = None
        self.evaluations = []  # [episodios acumulados, fitness] de cada evaluación
        self.generations = []  # estadísticas de cada generación
        self.improvements = []  # [episodios, fitness, pesos] cada vez que mejora el mejor
        self.stop_reason = "budget"  # el AG lo cambia a "converged" si converge
        self.start_time = time.perf_counter()

    def can_evaluate(self):
        """¿Queda presupuesto para evaluar un individuo más?"""
        return self.episodes + len(self.scenarios) <= self.budget

    def evaluate(self, weights):
        """Fitness de un individuo. Consume ``n_scenarios`` episodios del presupuesto."""
        if not self.can_evaluate():
            raise RuntimeError("Presupuesto de episodios agotado")
        policy = Policy(weights, self.cfg["hidden"])
        returns = []
        for seed in self.scenarios:
            ret, steps = run_episode(self.env, policy, seed)
            returns.append(ret)
            self.episodes += 1
            self.env_steps += steps
        fitness = float(np.mean(returns))
        self.evaluations.append([self.episodes, fitness])
        if fitness > self.best_fitness:
            self.best_fitness = fitness
            self.best_weights = np.array(weights, dtype=np.float64)
            self.best_found_at_episode = self.episodes
            self.improvements.append([self.episodes, fitness, self.best_weights.tolist()])
        return fitness

    def log_generation(self, population, fitness):
        """Registra estadísticas de una población (para las figuras de análisis)."""
        pop = np.asarray(population)
        fit = np.asarray(fitness)
        self.generations.append(
            {
                "generation": len(self.generations),
                "size": len(fit),
                "episodes": self.episodes,
                "best": float(fit.max()),
                "median": float(np.median(fit)),
                "mean": float(fit.mean()),
                # diversidad: distancia media de cada individuo al centroide de la población
                "diversity": float(np.linalg.norm(pop - pop.mean(axis=0), axis=1).mean()),
            }
        )

    def elapsed(self):
        """Tiempo transcurrido desde la creación del evaluador."""
        return time.perf_counter() - self.start_time

    def result(self):
        """Resumen de la ejecución (se guarda como JSON)."""
        return {
            "episodes_used": self.episodes,
            "env_steps": self.env_steps,
            "wall_time_s": round(self.elapsed(), 2),
            "best_fitness": self.best_fitness,
            "best_found_at_episode": self.best_found_at_episode,
            "stop_reason": self.stop_reason,
            "best_weights": self.best_weights.tolist(),
            "evaluations": self.evaluations,
            "generations": self.generations,
            "improvements": self.improvements,
        }
