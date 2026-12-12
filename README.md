# Entrenamiento de Algoritmo Evolutivo para LunarLander-v3

Proyecto final de Computación Evolutiva (MUIA, UPM). Buscamos con algoritmos evolutivos
la red neuronal que controla la nave de `LunarLander-v3` (Gymnasium), con un algoritmo
evolutivo **jerárquico**:

1. **Arquitectura:** programación genética guiada por gramáticas (PGGG), con árboles de
   derivación, población inicial con GBIM, cruce de Whigham y mutación GBM. La gramática
   genera redes de 1 a 3 capas ocultas, de 4 a 32 neuronas y con `relu` o `tanh` en cada capa.
2. **Pesos:** cada arquitectura de la población se entrena con un AG de codificación real
   hasta que converge, o hasta un límite de episodios.

## Instalación

Hace falta Python 3.10–3.12 y [uv](https://docs.astral.sh/uv/). Con `pip` también
funciona.

```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m unittest discover -s tests   # unos 2 s; tiene que salir todo en verde
```

## Qué hay en el repositorio

```text
lunar_lander_evolution.ipynb  el notebook del proyecto: aquí se lanzan TODOS los experimentos
lunar_evo/                    código común que importa el notebook
  architectures/              PGGG: gramática, árboles de derivación, GBIM, cruce WX, mutación GBM
  operators/                  operadores del AG de pesos: torneo, cruces (MMX, BLX...), mutación
  algorithms/                 ga_weights.py (AG de pesos) y ga_architectures.py (algoritmo jerárquico)
  evaluation/                 entorno, escenarios, evaluación de pesos y de arquitecturas, presupuesto
  network.py                  la red (MLP) y cómo se convierte en un vector de pesos
  experiments.py              configs (DEFAULTS, make_config) y run_variants
  analysis.py                 tabla resumen con IC95, figuras y robustez final
  replay.py                   ver jugar a una red (trayectorias, fotogramas)
  persistence.py              guardar y cargar una red en .npz (de Manual_lunar)
  demonstrations.py           dataset de demostraciones humanas (de Manual_lunar)
  record_demonstrations.py    grabar demostraciones con el teclado (de Manual_lunar)
  supervised.py               clonación de comportamiento por backprop (de Manual_lunar; fuera de PLAN §0)
configs/                      robustness_scenarios.json (100 partidas para la evaluación final)
data/                         demostraciones humanas grabadas (de Manual_lunar)
models/                       modelos guardados en Manual_lunar, como referencia
tests/                        tests (unittest)
docs/                         decisiones de diseño, progreso e informe
results/                      salidas (no se versiona)
```

No hay scripts de consola: todo se hace desde
[lunar_lander_evolution.ipynb](lunar_lander_evolution.ipynb). Se guarda con las salidas,
así que también se puede leer sin ejecutarlo.

## Ideas clave en 1 minuto

- **Arquitectura:** las capas ocultas, p. ej. `[[8, "tanh"], [4, "relu"]]`. Su genotipo
  es un árbol de derivación de la gramática; su palabra, p. ej.
  `Input(8) -> Dense(8,tanh) -> Dense(4,relu) -> Dense(4,linear)`, es la red.
- **Pesos:** un vector de reales. La red 8-8-4 tiene 108.
- **Escenarios:** cada partida está fijada por una semilla. Hay tres grupos que no se
  solapan:
  - **fitness** (5): el AG de pesos maximiza el retorno medio en ellos;
  - **selección** (10): partidas no vistas con las que se puntúa una arquitectura. La
    diferencia `fitness − selección` mide el sobreajuste;
  - **robustez** (100): solo al final.
- **Convergencia:** el AG de pesos para tras `patience` generaciones sin mejorar; PGGG,
  tras `arch_patience` generaciones sin mejorar. Los límites (`inner_budget`,
  `arch_max_generations`, `budget_episodes`) solo están por seguridad.
- **Presupuesto:** se mide en **episodios** (partidas jugadas) y lo cuenta todo.
- **Semilla de ejecución:** fija el azar del algoritmo. Cada variante se ejecuta con 5
  semillas y se compara la media con su IC95.

## Cómo se hace una prueba

Cada prueba es una sección nueva del notebook con una llamada a `run_variants`:

```python
base = make_config(arch_pop_size=20, n_workers=3)
groups = run_variants("mi_prueba", {           # carpeta results/mi_prueba/
    "pggg": base,                               # la referencia
    "random_arch": {**base, "arch_search": "random"},   # cambia UN solo factor
})
display(Markdown(analysis.summary(groups)))     # tabla: media, IC95, por semilla
analysis.plot_progress(groups)                  # mejor resultado frente a episodios
```

- Las claves válidas de una config, y sus valores por defecto, están en `DEFAULTS` en
  [lunar_evo/experiments.py](lunar_evo/experiments.py). Una clave mal escrita da error.
- Las ejecuciones que faltan se lanzan todas en paralelo; las que ya existen se cargan.
  Con `rerun=True` se repiten.
- `n_workers` > 1 entrena en paralelo las arquitecturas de cada generación. El total de
  procesos es ejecuciones × `n_workers`: ajústalo a los núcleos de la máquina.
- Después de la tabla y las figuras, unas **observaciones** comprobadas con los datos..

Cada ejecución genera un fichero, `results/<experimento>/<nombre>_s<semilla>.json`, con la
config, el mejor individuo (arquitectura y pesos) y el historial completo.
El jerárquico escribe además, en cada generación, `<nombre>_s<semilla>.best.json` con el
mejor individuo y las 10 mejores arquitecturas con sus pesos.

## Añadir algo nuevo

- **Un operador o una variante del AG:** en [lunar_evo/operators/](lunar_evo/operators/)
  (pesos) o [lunar_evo/architectures/](lunar_evo/architectures/) (arquitecturas), con una
  clave nueva en `DEFAULTS` para activarlo.
- **Un método nuevo:** una función en un módulo de `lunar_evo/` y una rama más en
  `run_experiment` ([lunar_evo/experiments.py](lunar_evo/experiments.py)).
- Siempre con un test en [tests/](tests/) que compruebe que respeta el presupuesto.

Prohibido (PLAN §0): RL (PPO, DQN...), imitación, backprop, NEAT y CMA-ES.

## Robustez

`analysis.robustness(run, wind=False)` juega el mejor individuo de una ejecución en 100
escenarios que el AG nunca vio (`configs/robustness_scenarios.json`). No se usa para
elegir configuraciones.

## Compartir resultados y pesos

`results/` no se versiona (son cientos de MB). Hay dos niveles:

**1. Las mejores redes, en git (`models/`).** La última celda del notebook copia ahí la mejor red
de cada método (elegida por validación), el top 10 de cada semilla del PGGG y la tabla resumen:

| Fichero | Qué es |
| --- | --- |
| `models/pggg_light_best.npz` | mejor red del PGGG (sección 6) |
| `models/fixed_ga_rank_blx.npz`, `fixed_ga_rank_blx_shaping.npz` | mejor red del AG de red fija (sección 7.1) |
| `models/behavior_cloning_best.npz` | mejor red de clonación de comportamiento (sección 7.2) |
| `models/hierarchical_light/` | `pggg_s<semilla>.best.json` (top 10 con pesos), `best_overall.json`, `summary.csv` |

Para usar una red sin entrenar nada:

```python
from lunar_evo.persistence import load_policy
from lunar_evo.experiments import DEFAULTS
from lunar_evo.evaluation import episode_returns

weights, hidden, meta = load_policy("models/pggg_light_best.npz")
cfg = {**DEFAULTS, "hidden": hidden}
episode_returns(weights, cfg, meta["validation_scenarios"])  # sus 50 partidas de validación
```

**2. Los resultados completos, en un zip fuera de git** (Drive, Teams o un *release* de GitHub).
Con ellos el notebook carga todas las ejecuciones en vez de repetirlas (`RERUN = False`).

Quien tiene los resultados crea el zip desde la raíz del repo (sin los checkpoints `.pkl`):

```powershell
python -c "import zipfile, pathlib; z = zipfile.ZipFile('resultados.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f, f.as_posix()) for f in pathlib.Path('results').rglob('*') if f.is_file() and f.suffix != '.pkl']"
```

Quien lo recibe lo descomprime en la raíz del repo, de modo que quede `results/<experimento>/...`:

```powershell
Expand-Archive resultados.zip -DestinationPath .     # Windows
```

```bash
unzip resultados.zip                                 # Linux / macOS
```

`*.zip` está en `.gitignore`, así que el zip no se sube al repositorio por error.

## Integrado de las ramas `Manual_lunar` y `work/align-current-main`

Lo útil de las dos ramas de Luis está en `main` **sin cambiar nada por defecto** (un test lo
comprueba, y una ejecución con los valores por defecto da el mismo resultado bit a bit):

- `selection = "rank"`: selección por rangos en el AG de pesos (por defecto, torneo).
- `reward_shaping = True`: el fitness usa la recompensa modificada de `Manual_lunar`. La
  selección, la validación y la robustez se miden siempre con la recompensa original.
- `analysis.final_evaluation(modelos, wind)`: compara redes (JSON de resultados, dict o `.npz`)
  en las 100 partidas de robustez. Solo para la evaluación final.
- Demostraciones humanas y clonación de comportamiento por backprop (`supervised.py`). PLAN §0
  lo prohíbe: es solo una referencia, no un método del proyecto. Grabar más demostraciones
  (abre una ventana; es la única herramienta de consola):
  `python -m lunar_evo.record_demonstrations --episodes 10 --output data/mis_demos.npz`.

La sección 7 del notebook reproduce sus entrenamientos y los valida igual que el resto. Los
scripts de consola de esas ramas (entrenar, evaluar, visualizar) no se han traído: se hace todo
desde el notebook.
