"""Ejecutar experimentos desde el notebook: configs, ejecuciones y resultados.

Una **config** es un diccionario con las claves de ``DEFAULTS``; se crea con
``make_config(**cambios)``, que da error si una clave está mal escrita.

Un **experimento** es un grupo de variantes (configs con nombre) ejecutadas con varias
semillas::

    groups = run_variants("mi_prueba", {"base": cfg, "otra": {**cfg, "pop_size": 80}})

Cada ejecución escribe ``results/<experimento>/<nombre>_s<semilla>.json`` con la config y
el resultado. Si ya existe, se carga en vez de repetirse (``rerun=True`` para forzarlo).
"""

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium
import numpy as np

from lunar_evo.algorithms import run_ga
from lunar_evo.algorithms.ga_architectures import run_hierarchical
from lunar_evo.evaluation import Evaluator

RESULTS = Path("results")

# Valores por defecto. Una config solo puede usar estas claves.
DEFAULTS = {
    "name": None,
    "method": "hierarchical",  # hierarchical | ga (solo el AG de pesos, red fija)
    # entorno y escenarios
    "enable_wind": False,
    "max_episode_steps": 1000,
    "reward_shaping": False,  # True: fitness con la recompensa modificada de Manual_lunar
    "n_scenarios": 5,  # fitness = retorno medio en estos escenarios fijos
    "n_selection_scenarios": 10,  # partidas no vistas con las que se puntúa una arquitectura
    # red fija (solo method "ga"): capas ocultas [neuronas, activación]
    "hidden": [[8, "tanh"]],
    # presupuesto máximo de la ejecución, en episodios (límite de seguridad)
    "budget_episodes": 30_000,
    # AG de pesos
    "pop_size": 40,
    "selection": "tournament",  # tournament | rank (por rangos, de Manual_lunar)
    "tournament_k": 3,
    "elitism": 2,
    "crossover": "morphological",  # morphological (MMX) | blx | uniform | arithmetic | none
    "mmx_parents": 3,  # progenitores del cruce morfológico (impar)
    "mmx_explore": 1.0,  # escala de la ampliación del intervalo del MMX (1 = phi original)
    "p_crossover": 0.8,
    "blx_alpha": 0.5,
    "mutation_rate": 0.03,  # probabilidad de mutar cada gen
    "mutation_sigma": 0.2,
    "weight_clip": 5.0,
    "patience": 60,  # converge tras estas generaciones sin mejorar (0 = no parar)
    "min_delta": 1.0,  # mejora mínima del mejor fitness que cuenta como mejora
    "fitness_resample": False,  # True: partidas de fitness nuevas en cada generación
    "save_evaluation_details": False,  # guardar retornos de cada evaluación (JSON grande)
    "save_improvement_weights": True,  # guardar los pesos de cada mejora del mejor
    # jerárquico: PGGG de arquitecturas + AG de pesos por arquitectura
    "inner_budget": 60_000,  # máximo de episodios del AG de pesos por arquitectura
    "max_depth": 6,  # profundidad máxima D de los árboles: capas ocultas <= D - 3
    "arch_alpha": 0.99,  # score = α·retorno_selección − (1−α)·conexiones
    "arch_search": "ga",  # ga | random (control: árboles GBIM nuevos)
    "arch_pop_size": 20,
    "arch_tournament_k": 2,
    "arch_elitism": 1,
    "arch_p_crossover": 0.9,  # cruce de Whigham
    "arch_p_mutation": 0.0,  # mutación GBM (por descendiente; 0 = sin mutación)
    "arch_ensure_mutation_change": False,  # GBM reintenta hasta cambiar la red
    "arch_unique_children": False,  # descendientes = solo arquitecturas aún no entrenadas
    "arch_patience": 5,  # converge tras estas generaciones sin mejorar el mejor score
    "arch_min_delta": 0.0,  # mejora mínima del mejor score que cuenta como mejora
    "arch_max_generations": 50,
    "n_workers": 1,  # procesos para entrenar en paralelo las arquitecturas de una generación
}


def make_config(**changes):
    """Config = DEFAULTS + cambios. Da error si alguna clave no existe."""
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"claves desconocidas: {sorted(unknown)}")
    return {**DEFAULTS, **changes}


def run_experiment(cfg, seed, out_dir):
    """Una ejecución independiente. Devuelve la ruta del JSON de resultados."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # el jerárquico guarda su estado en cada generación y continúa desde él tras un corte
    checkpoint = out_dir / f"{cfg['name']}_s{seed}.checkpoint.pkl"
    if cfg["method"] == "hierarchical":
        # el mejor individuo y las mejores arquitecturas (con pesos), en cada generación
        best_path = out_dir / f"{cfg['name']}_s{seed}.best.json"
        outcome = run_hierarchical(cfg, rng, label=f"{cfg['name']} s{seed}",
                                   checkpoint=checkpoint, best_path=best_path)
    elif cfg["method"] == "ga":
        with Evaluator(cfg) as ev:
            run_ga(cfg, ev, rng)
            outcome = ev.result()
    else:
        raise ValueError(f"method desconocido: {cfg['method']!r}")

    result = {
        "name": cfg["name"],
        "seed": seed,
        "config": cfg,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
        },
        **outcome,
    }
    path = out_dir / f"{cfg['name']}_s{seed}.json"
    path.write_text(json.dumps(result))
    checkpoint.unlink(missing_ok=True)
    print(
        f"[{cfg['name']} s{seed}] mejor {result['best_fitness']:.1f} | "
        f"{result['episodes_used']} episodios ({result['stop_reason']}) | "
        f"{result['wall_time_s']:.0f} s"
    )
    return path


def load_groups(results_dir):
    """{nombre: [ejecución, ...]} de una carpeta de resultados, ordenadas por semilla."""
    groups = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        if path.name.endswith(".best.json") or path.name == "best_overall.json":
            continue  # resúmenes de mejores individuos, no ejecuciones
        run = json.loads(path.read_text())
        groups.setdefault(run["name"], []).append(run)
    for runs in groups.values():
        runs.sort(key=lambda r: r["seed"])
    return groups


def run_variants(experiment, variants, seeds=(0, 1, 2, 3, 4), rerun=False, max_parallel=None):
    """Ejecuta (o carga) cada variante {nombre: config} con cada semilla.

    Las ejecuciones que faltan se lanzan todas a la vez, una por proceso (como mucho
    ``max_parallel``; por defecto, tantas como núcleos). Devuelve {nombre: [ejecuciones]}.
    """
    out = RESULTS / experiment
    jobs = []
    for name, cfg in variants.items():
        cfg = {**make_config(**{k: v for k, v in cfg.items() if k != "name"}), "name": name}
        for s in seeds:
            if rerun or not (out / f"{name}_s{s}.json").exists():
                jobs.append((cfg, s))
    if jobs:
        workers = min(len(jobs), max_parallel or os.cpu_count())
        print(f"{experiment}: {len(jobs)} ejecuciones nuevas ({workers} en paralelo)")
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(run_experiment, *zip(*jobs), [out] * len(jobs)))
    groups = load_groups(out)
    return {name: groups[name] for name in variants}
