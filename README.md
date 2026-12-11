# Lunar Evo

Proyecto de computacion evolutiva aplicado al alunizador de Gymnasium.
Incluye grabacion de demostraciones humanas, aprendizaje supervisado por
backpropagation y optimizacion genetica de los pesos de una politica.

## Resultado actual

El mejor modelo disponible es `models/genetic_rank_blx_24k.npz`, entrenado con
seleccion por rangos y cruce BLX-alpha. El modelo supervisado de referencia es
`models/behavior_cloning_weighted.npz`. Ambos modelos, el dataset utilizado y
los resultados JSON ya estan disponibles en el workspace y no se han
modificado; no es necesario regenerarlos para ejecutar las evaluaciones
descritas abajo.

El dataset `data/demonstrations_space.npz` contiene 70 episodios y 11 221
transiciones. Distribucion de acciones (no-op, izquierda, motor principal,
derecha): 4 293, 989, 4 642 y 1 297.

| Evaluacion | Politica | Retorno medio | Aterrizajes estables | Retorno >= 200 |
|---|---|---:|---:|---:|
| Sin viento, semillas 3 000 000-3 000 099 | Supervisada | -104.27 | 1/100 (1 %) | 1 % |
| Sin viento, semillas 3 000 000-3 000 099 | Genetica rank + BLX | 201.72 | 80/100 (80 %) | 77 % |
| Sin viento, semillas 4 000 000-4 000 099 | Genetica rank + BLX | 218.94 | 87/100 (87 %) | 85 % |
| Con viento, semillas 5 000 000-5 000 099 | Supervisada | -164.77 | 1/100 (1 %) | 1 % |
| Con viento, semillas 5 000 000-5 000 099 | Genetica rank + BLX | 85.26 | 41/100 (41 %) | 41 % |

La tasa de aterrizaje estable requiere contacto de ambas patas, velocidades
lineales bajas y poca velocidad angular. La prueba con semillas 4 000 000 fue
una evaluacion fresca; las semillas 3 000 000 y 5 000 000 se han reutilizado
para comparaciones y conviene considerarlas conjuntos de validacion.

## Requisitos e instalacion

El flujo se ha probado con Python 3.12.3 en Linux/WSL. Desde la raiz del
repositorio:

```bash
python3 -m venv lunar_env
lunar_env/bin/python -m pip install --upgrade pip
lunar_env/bin/python -m pip install -r requirements.txt
```

`requirements.txt` instala NumPy y Gymnasium con Box2D. El entorno local
`lunar_env/` esta excluido de Git. Los comandos de esta guia usan directamente
el Python del entorno, por lo que no hace falta activarlo.

## Reproducir el flujo paso a paso

### 1. Comprobar el codigo

```bash
lunar_env/bin/python -m unittest discover -s tests -v
lunar_env/bin/python -m compileall -q lunar_evo tests
git diff --check
```

### 2. Grabar demostraciones humanas (opcional)

El dataset utilizado ya esta guardado en `data/demonstrations_space.npz`.
Para crear una nueva copia desde cero, usa otro nombre de salida para no
sobrescribir ni mezclar el archivo existente:

```bash
lunar_env/bin/python -m lunar_evo.record_demonstrations \
  --episodes 20 --output data/demonstrations_repro.npz --seed 42 \
  --step-delay 0.05

lunar_env/bin/python -m lunar_evo.record_demonstrations \
  --episodes 20 --output data/demonstrations_repro.npz --seed 43 \
  --step-delay 0.05 --append

lunar_env/bin/python -m lunar_evo.record_demonstrations \
  --episodes 30 --output data/demonstrations_repro.npz --seed 44 \
  --step-delay 0.05 --append
```

Controles: izquierda/derecha para los motores laterales, Espacio o flecha
arriba para el motor principal y ninguna tecla para no-op. Los motores
laterales tambien aplican torque; usalos en pulsos cortos y corrige la
rotacion. `Enter` guarda el episodio actual y comienza el siguiente; `Esc`
termina la grabacion. `--step-delay` ralentiza la interfaz, no la fisica. El
grabador no sobrescribe un dataset existente: para continuar una grabacion usa
`--append`.

### 3. Entrenar la politica supervisada

Este es el comando usado para el modelo de referencia:

```bash
lunar_env/bin/python -m lunar_evo.train_supervised \
  --data data/demonstrations_space.npz \
  --output models/behavior_cloning_weighted.npz \
  --hidden 16:tanh \
  --epochs 100
```

El comando de entrenamiento guarda el modelo en `--output`. Si quieres
conservar el modelo existente, cambia la ruta de salida antes de volver a
entrenar.

La validacion separa episodios completos para no mezclar transiciones
correlacionadas. Los episodios con mejor retorno reciben mayor peso, limitado
al rango 0.5-3.0 y normalizado por el numero de transiciones.

Si se grabo el dataset nuevo del paso anterior, cambia `--data` a
`data/demonstrations_repro.npz` y `--output` a un nombre distinto para
conservar los modelos existentes.

### 4. Entrenar el algoritmo genetico final

Este es el entrenamiento que produjo `models/genetic_rank_blx_24k.npz`:

```bash
lunar_env/bin/python -m lunar_evo.train_ga \
  --output models/genetic_rank_blx_24k.npz \
  --hidden 16:tanh \
  --population 20 \
  --scenarios 12 \
  --budget-episodes 24000 \
  --selection rank \
  --crossover blx \
  --blx-alpha 0.5 \
  --crossover-probability 0.8 \
  --elitism 1 \
  --mutation-rate 0.1 \
  --mutation-sigma 0.1 \
  --weight-clip 5.0 \
  --patience 100 \
  --min-delta 1.0 \
  --seed 42
```

El presupuesto corresponde a episodios de entorno: 24 000 episodios con 12
escenarios por individuo permiten evaluar 2 000 individuos. Con una poblacion
de 20, el entrenamiento informo 105 generaciones y uso todo el presupuesto.
El modelo guarda tambien los cinco mejores individuos encontrados.

### 5. Comparar sin viento

La evaluacion usa las mismas 100 semillas para ambos modelos:

```bash
lunar_env/bin/python -m lunar_evo.evaluate_policies \
  models/behavior_cloning_weighted.npz \
  models/genetic_rank_blx_24k.npz \
  --episodes 100 \
  --seed 3000000 \
  --output results/comparison_rank_blx_24k.json
```

Para repetir la comprobacion con las semillas frescas 4 000 000-4 000 099:

```bash
lunar_env/bin/python -m lunar_evo.evaluate_policies \
  models/behavior_cloning_weighted.npz \
  models/genetic_rank_blx_24k.npz \
  --episodes 100 \
  --seed 4000000 \
  --output results/comparison_fresh.json
```

### 6. Evaluar con viento

El modelo final se entreno sin viento. Este comando mide su generalizacion a
viento y crea `results/comparison_wind.json`:

```bash
lunar_env/bin/python -m lunar_evo.evaluate_policies \
  models/behavior_cloning_weighted.npz \
  models/genetic_rank_blx_24k.npz \
  --episodes 100 \
  --seed 5000000 \
  --enable-wind \
  --output results/comparison_wind.json
```

### 7. Ver la animacion

La visualizacion muestra en paralelo los cinco mejores individuos guardados en
el archivo. La semilla 3 000 099 fue elegida porque era un escenario dificil
para los candidatos anteriores:

```bash
lunar_env/bin/python -m lunar_evo.visualize_ga \
  models/genetic_rank_blx_24k.npz \
  --seed 3000099 \
  --fps 12
```

Pulsa `Esc` o cierra la ventana para salir.

## Parametros actuales y cambios respecto a las pruebas iniciales

### Entorno y recompensa

| Parametro | Valor actual | Funcion |
|---|---:|---|
| `vertical_velocity_weight_far` | 0.5 | Tolerancia a velocidad vertical lejos del suelo |
| `vertical_velocity_weight_near` | 1.5 | Peso al acercarse a la superficie |
| `braking_altitude` | 0.5 | Altura normalizada donde aumenta el peso de frenado |
| `landing_alignment_deadband` | 0.15 | Error minimo para guiar correcciones laterales |
| `max_landing_time` | 2.0 s | Horizonte maximo para estimar la posicion de aterrizaje |
| `lateral_action_reward` / `wrong_lateral_action_penalty` | +1 / -1 | Guia el uso del motor lateral hacia el centro |
| `braking_action_reward` | +1 | Guia el motor principal si la caida supera la velocidad segura |
| `safe_descent_speed_base` / `safe_descent_speed_gain` | 0.2 / 0.75 | Umbral: `0.2 + 0.75 * sqrt(altura)` |
| `max_braking_angle` | 0.35 rad | Solo guia el motor principal si la nave esta casi vertical |
| Criterio estable | `abs(vx), abs(vy) <= 0.15`, `abs(velocidad angular) <= 0.1` | Ambas patas apoyadas; no impone angulo ni espera varios pasos |
| `stable_landing_reward` | +100 | Bonus al cumplir el criterio de contacto estable |
| `unstable_landing_penalty` | -100 | Cancela el bonus nativo si no cumple el aterrizaje estable |
| `timeout_penalty` | -100 | Episodio agotado sin aterrizaje estable |

La regla de aterrizaje estable es inmediata: no exige permanecer varios pasos
en contacto ni estar perfectamente horizontal. La fisica de LunarLander no se
modifica y la politica sigue eligiendo las acciones; las recompensas de guia
no fuerzan motores. Se conserva la penalizacion nativa de -100 por choque.

### Algoritmo genetico

| Parametro | Valor de la ejecucion final |
|---|---:|
| Arquitectura | `16:tanh` |
| Poblacion | 20 |
| Escenarios por individuo | 12 |
| Presupuesto | 24 000 episodios / 2 000 individuos |
| Seleccion | `rank`, seleccion por rangos sin repetir padres en el grupo |
| Cruce | `blx` (BLX-alpha), `alpha=0.5` |
| Probabilidad de cruce | 0.8 |
| Elitismo | 1 |
| Mutacion gaussiana | tasa 0.1, sigma 0.1, pesos limitados a `[-5, 5]` |
| Paciencia / mejora minima | 100 generaciones / 1.0 |
| Semilla del GA | 42 |

Respecto a las primeras pruebas se aumento el presupuesto y el numero de
escenarios, se cambio la seleccion por torneo a rangos y se sustituyo el cruce
aritmetico por BLX-alpha. La seleccion por torneo y los otros cruces siguen
disponibles en `train_ga`.

## Iteraciones importantes

| Modelo/experimento | Ajuste principal | Resultado sin viento |
|---|---|---:|
| `genetic_stable_v3.npz` | Aterrizaje inmediato con ambas patas | 15 % estables |
| `genetic_predictive.npz` | Potencial predictivo de posicion y mayor peso vertical lejano; experimento descartado | 0 % estables |
| `genetic_guided.npz` | Guia por accion lateral y frenado | 8 % estables |
| `genetic_rank_blx_24k.npz` | 24 000 episodios, 12 escenarios, seleccion rank y cruce BLX | 80 % estables |

La ultima version de la guia conserva los parametros de la ejecucion final; el
potencial predictivo que se descarto no forma parte del modelo final.

## Archivos y persistencia

Las demostraciones, politicas y resultados se guardan en archivos NumPy `.npz`
y JSON. No se requiere una base de datos. Los artefactos actuales se conservan
en `data/`, `models/` y `results/`; las instrucciones de recreacion usan
nombres alternativos cuando corresponde para evitar sobrescribirlos.

El entrenamiento genetico actual optimiza los pesos de una arquitectura fija.
La evolucion automatica de arquitecturas neuronales queda fuera de esta
comparacion; `--hidden` permite probar arquitecturas fijas distintas.
