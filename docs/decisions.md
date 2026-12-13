# Decisiones de diseño

Lo que está fijado y por qué. Si alguien quiere cambiar algo de aquí, lo hablamos en equipo
y añadimos una entrada con la fecha.

## Entorno

- `LunarLander-v3` con acciones discretas, sin viento y con un máximo de 1000 pasos.
- Box2D se instala con la rueda precompilada `box2d==2.3.10`, que no necesita
  compilador.
- Las redes son de NumPy puro. Son pequeñas y no hace falta PyTorch.

## Codificación (genotipo)

- La red tiene capas ocultas `hidden = [[neuronas, activación], ...]`, entrada 8 y
  salida `Dense(4, linear)`. Cada capa oculta tiene su propia activación (`relu` o
  `tanh`).
- Los pesos son un vector plano de reales.
- Acción = `argmax` de la salida: la política es determinista.
- Orden del vector: capa a capa, la matriz `W` (aplanada fila a fila) y después el sesgo
  `b`.
- Inicialización Glorot: `W ~ U(-a, a)` con `a = sqrt(6/(n_in+n_out))`; sesgos a 0.

## Función de fitness

- **fitness = retorno medio en `n_scenarios` escenarios fijos.** Un escenario es la
  semilla de la partida y fija el terreno y el empujón inicial.
- Todos los individuos y todos los métodos juegan las mismas partidas, así que el fitness
  es determinista.
- Con 5 escenarios: 1337172, 1916494, 1595699, 1137598 y 1868009.
- La recompensa es la original del entorno, sin *shaping*. No se descartan partidas.

## Presupuesto

- Se mide en **episodios** jugados. Evaluar un individuo cuesta `n_scenarios` episodios.
- Todo lo que evalúa cuenta: población, hijos y, en el futuro, la búsqueda local. El
  `Evaluator` lo controla y no deja pasarse.
- Para comparar métodos, siempre el mismo presupuesto.

## Algoritmo jerárquico con PGGG (2026-12-08)

Sustituye a la primera versión con evolución gramatical por codones. Operadores de PGGG:
árboles de derivación, GBIM, cruce de Whigham y mutación GBM.

- **Gramática (2026-12-09):** la de referencia del proyecto, elegida por el equipo en lugar
  de la metagramática G_{I,O,F}:

  ```
  <network>    ::= "Input(8)" "->" <hidden> "->" "Dense(4,linear)"
  <hidden>     ::= <hidden> "->" <layer> | <layer>
  <layer>      ::= "Dense(" <neurons> "," <activation> ")"
  <neurons>    ::= "4" | "8" | "12" | "16" | "24" | "32"
  <activation> ::= "relu" | "tanh"
  ```

  - Con G_{I,O,F} (recursiva) las capas tenían como mucho unas 13 neuronas con D = 15, y
    aparecían redes de decenas de capas de 1 o 2 neuronas.
  - La de referencia permite capas de 16–32 neuronas y acota el tamaño: 1884 redes, de 56
    a 2532 conexiones.
- **Individuo:** árbol de derivación. `<hidden>` es recursivo (decisión del equipo; antes
  enumeraba 1, 2 o 3 capas y el cruce solo podía intercambiar una capa, una activación o la
  red entera). Ahora WX puede intercambiar bloques con las primeras capas y cambiar así el
  número de capas. Un árbol con k capas mide k + 3; con D = 6 hay de 1 a 3 capas (las
  mismas 1884 redes).
- **GBIM sin sesgo hacia redes pequeñas** (decisión del equipo): se deriva hasta que el
  árbol alcanza su profundidad objetivo p (al azar en [L(S), D]). Así cada número de
  capas sale con probabilidad 1/3. Sin esto, salía un 67 % de redes de 1 capa (solo hay
  12) y una población de 40 tenía ~24 redes distintas; ahora tiene ~36.
- **Población inicial:** GBIM con la tabla de longitudes: profundidad objetivo al azar en
  [L(S), D] y producciones con PA + L(A ::= α) ≤ p.
- **Operadores:**
  - selección por torneo (k = 2);
  - cruce de Whigham (p = 0,9; dos hijos). Si un hijo supera D, se reintenta, y si no,
    se devuelven los padres;
  - mutación GBM desactivada (`arch_p_mutation` = 0, decisión del equipo 2026-12-09): solo
    explora el cruce;
  - reemplazo generacional con elitismo 1.
  - Se puede cruzar o mutar cualquier nodo no terminal salvo el axioma.
- **Evaluación de una arquitectura (módulo de entrenamiento):**
  - el AG de pesos **hasta que converge**: 60 generaciones seguidas sin que el mejor
    fitness mejore más de 1 punto, con un límite de 60000 episodios (`inner_budget`).
    Calibrado en el notebook con MMX y mutación 0,03: el AG mejora a saltos y las redes
    pequeñas y medianas se estabilizan entre 40000 y 60000 episodios;
  - su mejor red se juega en **10 escenarios de selección**, que no se usan para el
    fitness;
  - función de evaluación, maximizada: `score = α·retorno_selección − (1−α)·conexiones`
    con α = 0,99. Es la f = α·error + (1−α)·C_A, con retorno en
    lugar de error.
  - Cada arquitectura distinta se entrena una sola vez (caché).
- **Parada del nivel superior:** por convergencia, tras `arch_patience` generaciones sin
  mejorar el mejor score. `arch_max_generations` y `budget_episodes` son solo límites de
  seguridad.
- **Paralelismo:** las arquitecturas nuevas de cada generación se entrenan en paralelo
  (`n_workers`). Las semillas internas se sacan en orden, así que el resultado es el mismo
  con o sin paralelismo.
- **Control:** `arch_search: random` genera cada generación con árboles GBIM nuevos, con
  las mismas reglas de parada.

## Planteamiento de AG clásico (2026-12-07)

- El resultado de una ejecución es **el mejor individuo según su fitness**.
- No hay separación train/val/test. Al principio se usaba la terminología de
  aprendizaje automático y se quitó por confusa. Es una desviación de PLAN §3 que el
  equipo tiene que confirmar.
- Cada método se ejecuta con 5 semillas de ejecución y se reportan:
  - la media y el IC95 bootstrap del mejor fitness;
  - las curvas de mejor fitness frente a episodios.
- **Riesgo conocido:** el fitness se mide en los mismos escenarios en los que se optimiza,
  así que puede sobreajustarse a ellos.
- **Robustez:** se mide una sola vez al final con 100 escenarios nuevos
  (`configs/robustness_scenarios.json`).
- Desde 2026-12-08, el nivel de arquitecturas usa además los escenarios de selección (ver
  arriba).

## AG de pesos

- Generacional. Población 40 con red fija; 20 dentro del algoritmo jerárquico.
- Torneo k=3.
- Elitismo 2. Los élites no se re-evalúan porque su fitness no cambia.
- **Cruce morfológico (MMX)** (decisión del equipo 2026-12-09; antes,
  cruce uniforme):
  - 5 progenitores elegidos por torneo y p = 0,8;
  - los genes se normalizan de [−5, 5] a [0, 1];
  - diversidad de cada gen: g = max − min;
  - intervalo de cruce: [min + φ(g), max − φ(g)], con φ lineal a trozos: φ(0) = −0,001,
    φ(0,54⁻) = −0,133, φ(0,54⁺) = 0, φ(1) = 0,226. φ(0) se toma negativo para que un
    gen convergido no dé un intervalo vacío;
  - dos descendientes: o al azar en el intervalo y o' = min + max − o.
  - Los demás cruces (BLX-α, uniforme, aritmético) también dan dos descendientes; si no
    hay cruce, los progenitores pasan como descendientes.
- Mutación gaussiana por gen: tasa 0,03 (decisión del equipo 2026-12-09; antes 0,1, con la
  que la red de 2532 pesos no aprendía), σ=0,2 y pesos recortados a ±5.
- Termina cuando converge (`patience` generaciones sin mejorar más de `min_delta`) o
  cuando no queda presupuesto para otro hijo; en ese caso la última generación puede
  quedar incompleta.
- Son hiperparámetros de partida (PLAN §5) y no se han ajustado.

## Código simple (2026-12-08)

- La primera versión tenía demasiadas capas: dataclasses, checkpoints, varios paquetes y
  ADR separados. Se simplificó para que cualquiera del equipo pueda leer y ampliar el
  código sin ayuda.
- Pocos módulos en `lunar_evo/` y un JSON por ejecución.
- Sin scripts de consola (2026-12-09): todos los experimentos se lanzan desde
  `lunar_lander_evolution.ipynb`, en la raíz, con `run_variants`.

## Organización del código en subpaquetes

- `lunar_evo/` se reparte en `architectures/` (PGGG), `operators/` (operadores del AG de
  pesos), `algorithms/` (AG de pesos y algoritmo jerárquico) y `evaluation/` (entorno,
  escenarios, evaluadores y presupuesto). Sustituyen a `gggp.py`, `ga.py`, `fitness.py` y
  `hierarchical.py`.
- GBIM conserva la versión que deriva hasta alcanzar la profundidad objetivo. Así, con la
  misma semilla, el código nuevo genera la misma población y reproduce las ejecuciones
  guardadas en `results/`.
- Claves nuevas en `DEFAULTS`: `arch_min_delta`, `arch_ensure_mutation_change`,
  `save_evaluation_details` y `save_improvement_weights`.

## Partidas de fitness nuevas en cada generación (`fitness_resample`)

- Es una opción del AG de pesos para que no memorice unas partidas fijas.
- Al empezar cada generación se sacan `n_scenarios` partidas al azar de las 5000 reservadas para fitness. La élite se vuelve a evaluar con ellas.
- El resultado es el mejor individuo de la última generación, no el máximo histórico, que premiaría al individuo que tuvo partidas fáciles.
- Desactivada por defecto. Se compara con 5 y 15 partidas fijas en la sección 3 del notebook.

## Exploración del cruce morfológico (`mmx_explore`)

- Escala la parte negativa de φ, la que ensancha el intervalo de cada gen. La parte positiva (estrechar genes dispersos) no cambia.
- 1 = φ original (por defecto, resultados idénticos); < 1 explora menos; 0 = los hijos quedan dentro del rango de los progenitores.
- Junto con `mmx_parents` permite ajustar cuánto explora el MMX. Se compara en la sección 5 del notebook.

## Cruce morfológico con 3 progenitores por defecto

- `mmx_parents = 3` por defecto: en la sección 5 del notebook validó mejor que 5 (141,8 frente a 74,3 de media; +67 [−1; 136] por pares).
- Las secciones 3–5 fijan `mmx_parents = 5` en sus configs, para que coincidan con los resultados guardados.

## Guardado por generación del jerárquico

- Una ejecución del jerárquico dura horas. `run_experiment` guarda el estado al final de cada generación en `results/<experimento>/<nombre>_s<semilla>.checkpoint.pkl`: población, arquitecturas entrenadas con sus pesos, contadores y estado del generador aleatorio.
- Si el fichero existe al lanzar, la ejecución continúa desde él y el resultado es idéntico al de una sin cortes (test). Un checkpoint de otra configuración da error.
- Al terminar se escribe el JSON de resultados y se borra el checkpoint.
- Además, en cada generación se reescribe `<nombre>_s<semilla>.best.json` con el mejor individuo y las 10 mejores arquitecturas por score, con sus pesos (2026-12-12). No se borra al terminar, así que si una ejecución se corta queda la mejor red encontrada hasta entonces. `load_groups` ignora estos ficheros y también `best_overall.json`.

## Jerárquico ligero (2026-12-12, propuesta pendiente de confirmar en equipo)

- La configuración completa de la sección 6 costaba ~2,3 M de episodios por generación y semilla y se cortó tras 7,5 h en la generación 4, con el mejor score casi plano desde la generación 0.
- Medido: el paso de Box2D (~22 µs) domina el coste; la red cuesta 4–8 µs y quitar los wrappers de Gymnasium solo da un 4 %. Solo se acelera de verdad gastando menos episodios.
- Config ligera (`HIER_LIGHT`, experimento `hierarchical_light`): AG de pesos con población 20, paciencia 60 y como mucho 90 000 episodios; PGGG con población 12, paciencia 3 y como mucho 6 generaciones. Lo demás no cambia.
- Calibración (6 redes × 2 semillas, 30 partidas de selección): completa +86 con ~96 000 episodios por red; ligera +37 con ~47 000; con paciencia 30, −1. La configuración completa se conserva como `HIER_FULL` (`LIGHT = False`).

## Integración de las ramas de Luis (2026-12-12)

- De `Manual_lunar` (partía de un `main` antiguo) y `work/align-current-main` se trae lo útil,
  adaptado a las convenciones de `main`, sin fusionar las ramas. Nada cambia por defecto.
- **Selección por rangos:** `selection = "rank"`; por defecto, torneo.
- **Reward shaping:** en `Manual_lunar` estaba siempre activo dentro de `make_env`, y terminaba el
  episodio al detectar un aterrizaje "estable". Ahora es `reward_shaping` (por defecto `False`) y
  solo lo usa el `Evaluator` del AG de pesos: selección, validación y robustez siempre con la
  recompensa original, que es la que se reporta (ver "Función de fitness").
- **Backprop e imitación** (`supervised.py`, `demonstrations.py`, dataset en `data/`): PLAN §0 los
  prohíbe. Se incluyen por decisión del equipo solo como referencia, marcados así en el notebook.
- **Evaluación final común:** `analysis.final_evaluation`, de `work/align-current-main`, sin su
  CLI ni su README (que sustituía al de `main`).
- No se traen los scripts de consola, los resultados JSON versionados ni el resto de modelos.
  `.gitignore` deja versionar `data/*.npz` y `models/*.npz`.

## Evaluación final en test (2026-12-13)

- La red final se elige **solo por validación** (media en las 50 partidas de selección no usadas) entre las candidatas: la mejor de cada semilla del jerárquico ligero, las dos exportadas del AG de red fija y la de clonación de comportamiento. Gana el jerárquico s0 (12-12-4 tanh, 265.0).
- Solo esa red se juega en los 100 escenarios de `configs/robustness_scenarios.json`, una vez, sin y con viento (sección 8 del notebook): 259.3 [248.3, 269.7] y 93/100 aterrizajes sin viento; 115.8 [89.9, 142.2] y 43/100 con viento. No se cambia nada a partir de ellos. Resultados en `models/final_evaluation.json`.
- `replay.save_gif` guarda partidas en `figures/`, que se versiona (excepción a `*.gif` en `.gitignore`).
