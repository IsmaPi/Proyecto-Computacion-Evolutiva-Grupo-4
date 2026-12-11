"""Muestra en paralelo los cinco mejores individuos de un modelo genetico."""

import argparse
from pathlib import Path

import numpy as np

from lunar_evo.network import Policy
from lunar_evo.persistence import load_policy

ACTION_NAMES = ("no-op", "izquierda", "motor principal", "derecha")
TILE_WIDTH = 400
TILE_HEIGHT = 300
GRID_COLUMNS = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Modelo generado por lunar_evo.train_ga.")
    parser.add_argument("--seed", type=int, default=3_000_000)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    if args.seed < 0 or args.seed + 1 > 2**32 or args.fps < 1:
        parser.error("--seed debe caber en 32 bits y --fps debe ser positivo.")

    _, hidden, metadata = load_policy(args.model)
    candidates = metadata.get("top_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(
            "El modelo no incluye el archivo de los cinco mejores individuos. "
            "Vuelve a ejecutar train_ga con esta version."
        )

    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError(
            "La visualizacion necesita pygame; instala "
            "`gymnasium[box2d]` desde requirements.txt."
        ) from exc

    from lunar_evo.evaluation.environment import make_env

    cfg = metadata.get("config", {})
    env_cfg = {
        "enable_wind": bool(cfg.get("enable_wind", False)),
        "max_episode_steps": int(cfg.get("max_episode_steps", 1000)),
    }

    pygame.init()
    screen = pygame.display.set_mode(
        (GRID_COLUMNS * TILE_WIDTH, 2 * TILE_HEIGHT)
    )
    pygame.display.set_caption("Lunar Evo - mejores individuos")
    font = pygame.font.Font(None, 18)
    clock = pygame.time.Clock()
    agents = []

    try:
        for rank, candidate in enumerate(candidates[:5], start=1):
            candidate_weights = np.asarray(
                candidate["weights"],
                dtype=np.float64,
            )
            agent = {
                "rank": rank,
                "fitness": float(candidate["fitness"]),
                "policy": Policy(candidate_weights, hidden),
                "env": make_env(env_cfg, render_mode="rgb_array"),
                "return": 0.0,
                "steps": 0,
                "action": 0,
                "done": False,
                "status": "en vuelo",
            }
            agent["observation"], _ = agent["env"].reset(seed=args.seed)
            agents.append(agent)

        print(
            f"Mostrando {len(agents)} individuos en paralelo "
            f"con la semilla {args.seed}. Cierra la ventana o pulsa Esc "
            "para salir."
        )
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN
                    and event.key == pygame.K_ESCAPE
                ):
                    running = False
                    break
            if not running:
                break

            screen.fill((20, 20, 25))
            for index, agent in enumerate(agents):
                if not agent["done"]:
                    action = int(
                        agent["policy"](agent["observation"])
                    )
                    agent["action"] = action
                    (
                        agent["observation"],
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = agent["env"].step(action)
                    agent["return"] += float(reward)
                    agent["steps"] += 1
                    agent["done"] = terminated or truncated
                    if agent["done"]:
                        agent["status"] = info.get(
                            "termination_reason",
                            "fallo",
                        )

                frame = agent["env"].render()
                if frame is None:
                    raise RuntimeError(
                        "El entorno no devolvio una imagen rgb_array."
                    )
                surface = pygame.surfarray.make_surface(
                    np.transpose(frame, (1, 0, 2))
                )
                image_height = TILE_HEIGHT - 36
                surface = pygame.transform.scale(
                    surface,
                    (TILE_WIDTH, image_height),
                )
                x = (index % GRID_COLUMNS) * TILE_WIDTH
                y = (index // GRID_COLUMNS) * TILE_HEIGHT
                screen.blit(surface, (x, y + 36))
                summary = (
                    f"#{agent['rank']} train={agent['fitness']:.1f} "
                    f"test={agent['return']:.1f}"
                )
                screen.blit(
                    font.render(summary, True, (255, 255, 255)),
                    (x + 6, y + 2),
                )
                screen.blit(
                    font.render(
                        f"pasos={agent['steps']} "
                        f"accion={ACTION_NAMES[agent['action']]} "
                        f"estado={agent['status']}",
                        True,
                        (255, 255, 255),
                    ),
                    (x + 6, y + 18),
                )

            pygame.display.flip()
            clock.tick(args.fps)
    finally:
        for agent in agents:
            agent["env"].close()
        pygame.quit()


if __name__ == "__main__":
    main()
