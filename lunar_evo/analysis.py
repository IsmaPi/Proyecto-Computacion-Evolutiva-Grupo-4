"""Análisis de resultados: tabla resumen con IC95 bootstrap, figuras y robustez final.

Todas las funciones reciben ``groups = {nombre: [ejecución, ...]}`` (lo que devuelve
``experiments.run_variants``) y muestran las figuras en el notebook.

Sirven para los dos métodos. En una ejecución del AG de pesos (``method="ga"``) el valor
que se sigue es el fitness del mejor individuo. En una del algoritmo jerárquico es el
score del mejor arquitectura (``best_fitness``; cada punto de ``evaluations`` es una
arquitectura entrenada), y la tabla añade su retorno en las partidas de selección.
"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from lunar_evo.evaluation import episode_returns, robustness_scenarios

COLORS = ["#2a6fb0", "#d9822b", "#3a9e5f", "#b03a6f", "#6f5bb0", "#8a8a8a"]


def is_hierarchical(run):
    return run["config"]["method"] == "hierarchical"


def value_name(groups):
    """Nombre del valor que se compara: 'score' (jerárquico), 'fitness' (AG de pesos) o
    'fitness / score' si se mezclan los dos métodos (no son comparables entre sí)."""
    kinds = {is_hierarchical(r) for rs in groups.values() for r in rs}
    return {frozenset([True]): "score", frozenset([False]): "fitness"}.get(
        frozenset(kinds), "fitness / score"
    )


def best_so_far_at(run, episodes):
    """Mejor fitness encontrado hasta haber consumido ``episodes`` episodios (array)."""
    ev = np.array(run["evaluations"])
    best = np.maximum.accumulate(ev[:, 1])
    idx = np.searchsorted(ev[:, 0], episodes, side="right") - 1
    return np.where(idx >= 0, best[np.maximum(idx, 0)], np.nan)


def best_at(run, episodes):
    """(capas ocultas, pesos) del mejor encontrado hasta ``episodes`` episodios, o None.

    Jerárquico: la mejor arquitectura ya entrenada en ese momento. AG de pesos: el mejor
    individuo (hace falta ``save_improvement_weights``)."""
    if is_hierarchical(run):
        done = [e for e in run["architectures"] if e["episodes_cum"] <= episodes]
        if not done:
            return None
        best = max(done, key=lambda e: e["score"])
        return best["hidden"], best["weights"]
    found = [imp for imp in run["improvements"] if imp[0] <= episodes]
    return (run["config"]["hidden"], found[-1][2]) if found else None


def best_weights_at(run, episodes):
    """Pesos del mejor encontrado hasta ``episodes`` episodios (ver ``best_at``)."""
    found = best_at(run, episodes)
    return found[1] if found else None


def bootstrap_ci(values, n_boot=10_000, seed=0):
    """IC95 bootstrap de la media (la unidad es la ejecución)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(n_boot)]
    return np.quantile(means, 0.025), np.quantile(means, 0.975)


def bootstrap_diff_ci(a, b, n_boot=10_000, seed=0):
    """Diferencia de medias mean(a) - mean(b) y su IC95 bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return a.mean() - b.mean(), np.quantile(diffs, 0.025), np.quantile(diffs, 0.975)


def fmt_ci(values):
    lo, hi = bootstrap_ci(values) if len(values) > 1 else (np.nan, np.nan)
    return f"{np.mean(values):.1f} [{lo:.1f}, {hi:.1f}]"


def summary(groups, cuts=()):
    """Tabla Markdown: una fila por variante, con media [IC95] entre ejecuciones.

    En variantes jerárquicas añade el retorno en selección del mejor, su arquitectura en
    cada semilla y el número de arquitecturas entrenadas."""
    value = value_name(groups)
    hier = any(is_hierarchical(r) for rs in groups.values() for r in rs)
    extra = (
        " selección del mejor: media [IC95] | mejor arquitectura por semilla "
        "| arquitecturas entrenadas (mediana) |"
        if hier
        else ""
    )
    lines = [
        f"| variante | ejecuciones | episodios (mediana) | mejor {value}: media [IC95] "
        "| por semilla | mejor hallado en (episodio, mediana) | parada | tiempo (min, mediana) |"
        + extra,
        "|" + " --- |" * (8 + 3 * hier),
    ]
    for name, runs in groups.items():
        best = [r["best_fitness"] for r in runs]
        stops = ", ".join(f"{k} x{v}" for k, v in Counter(r["stop_reason"] for r in runs).items())
        row = (
            f"| {name} | {len(runs)} | {np.median([r['episodes_used'] for r in runs]):.0f} "
            f"| {fmt_ci(best)} | {', '.join(f'{b:.1f}' for b in best)} "
            f"| {np.median([r['best_found_at_episode'] for r in runs]):.0f} "
            f"| {stops} | {np.median([r['wall_time_s'] for r in runs]) / 60:.1f} |"
        )
        if hier:
            h = [r for r in runs if is_hierarchical(r)]
            archs = ", ".join(_short(r["best_architecture"]) for r in h)
            n_archs = f"{np.median([len(r['architectures']) for r in h]):.0f}" if h else "—"
            sel = fmt_ci([r["best_selection"] for r in h]) if h else "—"
            row += f" {sel} | {archs or '—'} | {n_archs} |"
        lines.append(row)
    names = sorted(groups, key=lambda n: -np.mean([r["best_fitness"] for r in groups[n]]))
    if len(names) == 2 and value != "fitness / score":  # mejor método - peor método
        a, b = ([r["best_fitness"] for r in groups[n]] for n in names)
        d, lo, hi = bootstrap_diff_ci(a, b)
        lines.append(f"\nDiferencia {names[0]} - {names[1]}: {d:.1f} [IC95 {lo:.1f}, {hi:.1f}]")
    if cuts:
        lines += [
            "",
            f"Mejor {value} hasta cada corte de presupuesto:",
            "",
            "| método | episodios | media [IC95] | por semilla | ejecuciones >= 200 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, runs in groups.items():
            for cut in cuts:
                vals = [float(best_so_far_at(r, cut)) for r in runs]
                lines.append(
                    f"| {name} | {cut} | {fmt_ci(vals)} | {', '.join(f'{v:.1f}' for v in vals)} "
                    f"| {sum(v >= 200 for v in vals)}/{len(vals)} |"
                )
    return "\n".join(lines)


def _short(architecture):
    """'Input(8) -> Dense(8,tanh) -> Dense(4,linear)' -> 'Dense(8,tanh)'."""
    return architecture.replace("Input(8) -> ", "").replace(" -> Dense(4,linear)", "")


def _finish(fig, out):
    """Guarda la figura en ``out`` o, si ``out`` es None, la muestra (notebook)."""
    fig.tight_layout()
    if out is None:
        plt.show()
    else:
        fig.savefig(out, dpi=130)
        plt.close(fig)


def plot_progress(groups, out=None):
    """Mejor fitness (o score) hasta el momento frente a episodios: mediana, IQR y cada
    ejecución. En el jerárquico, cada punto es una arquitectura entrenada."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for color, (name, runs) in zip(COLORS, groups.items()):
        first = max(r["evaluations"][0][0] for r in runs)
        last = max(r["evaluations"][-1][0] for r in runs)
        grid = np.linspace(first, last, 200)
        curves = np.array([best_so_far_at(r, grid) for r in runs])
        for c in curves:
            ax.plot(grid, c, color=color, alpha=0.25, lw=0.8)
        q1, med, q3 = np.nanquantile(curves, [0.25, 0.5, 0.75], axis=0)
        ax.plot(grid, med, color=color, lw=2, label=f"{name} (n={len(runs)})")
        ax.fill_between(grid, q1, q3, color=color, alpha=0.2)
    ax.set(xlabel="Episodios consumidos", ylabel=f"Mejor {value_name(groups)} hasta el momento")
    ax.set_title("Progreso: mediana e IQR entre ejecuciones")
    ax.grid(alpha=0.3)
    ax.legend()
    _finish(fig, out)


def plot_generations(groups, out=None, diversity=True):
    """Valor mediano de la población y diversidad por generación.

    AG de pesos: fitness mediano y distancia media al centroide (solo generaciones
    completas), frente a los episodios. Jerárquico: score mediano y número de arquitecturas
    distintas, frente a la generación (las últimas apenas gastan episodios: casi todas
    sus arquitecturas ya estaban entrenadas). Con diversity=False, solo el valor mediano."""
    fig, axes = plt.subplots(1, 2 if diversity else 1, figsize=(11, 4) if diversity else (5.5, 4), squeeze=False)
    axes = axes[0]
    for color, (name, runs) in zip(COLORS, groups.items()):
        for i, r in enumerate(runs):
            if is_hierarchical(r):
                gens = r["generations"]
                div = [g["n_unique"] for g in gens]
                x = [g["generation"] for g in gens]
            else:
                gens = [g for g in r["generations"] if g["size"] == r["config"]["pop_size"]]
                div = [g["diversity"] for g in gens]
                x = [g["episodes"] for g in gens]
            label = name if i == 0 else None
            axes[0].plot(x, [g["median"] for g in gens], color=color, lw=1, marker=".", label=label)
            if len(axes) > 1:
                axes[1].plot(x, div, color=color, lw=1, marker=".", label=label)
    value = value_name(groups)
    axes[0].set_ylabel(f"{value} mediano de la población".capitalize())
    if len(axes) > 1:
        axes[1].set_ylabel(
            "Arquitecturas distintas en la población"
            if value == "score"
            else "Diversidad (distancia media al centroide)"
        )
    for ax in axes:
        ax.set_xlabel("Generación" if value == "score" else "Episodios consumidos")
        ax.grid(alpha=0.3)
        ax.legend()
    _finish(fig, out)


def plot_final(groups, out=None):
    """Mejor fitness (o score) final de cada ejecución, por método."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    rng = np.random.default_rng(0)
    for i, (color, runs) in enumerate(zip(COLORS, groups.values())):
        vals = np.array([r["best_fitness"] for r in runs])
        ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color=color, zorder=3)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_ylabel(f"Mejor {value_name(groups)} final")
    ax.axhline(200, color="grey", ls="--", lw=0.8)
    ax.grid(alpha=0.3, axis="y")
    _finish(fig, out)


def robustness(run, wind=False):
    """Retornos del mejor individuo de una ejecución en los 100 escenarios de robustez.
    Usar SOLO al cerrar el proyecto, nunca para elegir configuraciones."""
    hidden = run.get("best_hidden", run["config"]["hidden"])
    cfg = {**run["config"], "hidden": hidden, "enable_wind": wind}
    return np.array(episode_returns(run["best_weights"], cfg, robustness_scenarios()))
