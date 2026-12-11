# LunarLander: entrenamiento y evaluación final

Esta rama parte del `main` actual e incorpora una evaluación común para comparar
políticas ya entrenadas. El entrenamiento PGGG se ejecuta desde
[lunar_lander_evolution.ipynb](lunar_lander_evolution.ipynb).

## Entrenar PGGG

Ejecuta la celda `HIER` del notebook. Lanza tres ejecuciones con semillas de algoritmo
`0`, `1` y `2`; sus resultados se guardan en:

```text
results/hierarchical_pggg/pggg_s0.json
results/hierarchical_pggg/pggg_s1.json
results/hierarchical_pggg/pggg_s2.json
```

Las 100 semillas de [configs/robustness_scenarios.json](configs/robustness_scenarios.json)
son exclusivamente para la evaluación final: no se usan para entrenar ni para elegir
modelos.

## Comparar políticas entrenadas

El modelo genético anterior está en la rama `Manual_lunar`, en
`models/genetic_rank_blx_24k.npz`. Si no tienes una copia local, recupérala sin cambiar
de rama:

```bash
git show Manual_lunar:models/genetic_rank_blx_24k.npz > /tmp/genetic_rank_blx_24k.npz
```

Después de ejecutar PGGG, compara ese modelo con sus tres ejecuciones:

```bash
lunar_env/bin/python -m lunar_evo.evaluate_final \
  /tmp/genetic_rank_blx_24k.npz \
  results/hierarchical_pggg/pggg_s0.json \
  results/hierarchical_pggg/pggg_s1.json \
  results/hierarchical_pggg/pggg_s2.json \
  --output results/comparacion_final.json
```

El comparador evalúa todas las políticas en las mismas 100 semillas, con el entorno
`LunarLander-v3` actual y 1000 pasos. Informa retornos y resultados por semilla; usa esta
prueba una vez al final, no para ajustar modelos.

**Alcance:** esto compara el rendimiento final de una política de AG de pesos de
`Manual_lunar` con políticas PGGG. Ambos son métodos evolutivos; esta rama no implementa
RL ni compara los procesos de entrenamiento como tal.
