"""Graba demostraciones humanas de LunarLander usando el teclado."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

from lunar_evo.demonstrations import (
    load_demonstrations,
    save_demonstrations,
)


def action_from_keys(left, right, thrust):
    """Convierte las teclas en una accion discreta de LunarLander."""
    if thrust:
        return 2
    if left:
        return 1
    if right:
        return 3
    return 0


def record(
    episodes,
    output,
    seed,
    enable_wind,
    max_episode_steps,
    append,
    step_delay=0.05,
):
    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError(
            "La grabacion manual necesita pygame. Instala "
            "`gymnasium[box2d]` desde requirements.txt."
        ) from exc
    from lunar_evo.evaluation.environment import make_env

    output = Path(output)
    if append:
        if not output.exists():
            raise FileNotFoundError(
                f"No existe el dataset que se quiere ampliar: {output}"
            )
        existing = load_demonstrations(output)
        first_episode_id = int(existing["episode_ids"].max()) + 1
    else:
        if output.exists():
            raise FileExistsError(
                f"{output} ya existe; usa --append para agregar episodios."
            )
        existing = None
        first_episode_id = 0

    rng = np.random.default_rng(seed)
    cfg = {
        "enable_wind": enable_wind,
        "max_episode_steps": max_episode_steps,
    }
    env = make_env(cfg, render_mode="human")

    observations = []
    actions = []
    episode_ids = []
    episode_seeds = []
    rewards = []
    terminated_flags = []
    truncated_flags = []

    print(
        "Controles: izquierda = motor izquierdo, Espacio = motor principal, "
        "derecha = motor derecho, sin tecla = no-op, Enter = guardar y pasar "
        "al siguiente episodio, Esc = terminar."
    )
    try:
        for episode in range(episodes):
            episode_seed = int(rng.integers(0, 2**31 - 1))
            observation, _ = env.reset(seed=episode_seed)
            episode_return = 0.0
            episode_steps = 0
            done = False
            requested_quit = False
            finish_episode = False

            while not done:
                for event in pygame.event.get():
                    if (
                        event.type == pygame.QUIT
                        or (
                            event.type == pygame.KEYDOWN
                            and event.key == pygame.K_ESCAPE
                        )
                    ):
                        requested_quit = True
                        break
                    if (
                        event.type == pygame.KEYDOWN
                        and event.key == pygame.K_RETURN
                    ):
                        finish_episode = True
                        break
                if requested_quit or finish_episode:
                    if observations and episode_ids[-1] == (
                        first_episode_id + episode
                    ):
                        truncated_flags[-1] = True
                    break

                pressed = pygame.key.get_pressed()
                action = action_from_keys(
                    pressed[pygame.K_LEFT],
                    pressed[pygame.K_RIGHT],
                    pressed[pygame.K_SPACE] or pressed[pygame.K_UP],
                )
                next_observation, reward, terminated, truncated, _ = (
                    env.step(action)
                )

                observations.append(
                    np.asarray(observation, dtype=np.float32).copy()
                )
                actions.append(action)
                episode_ids.append(first_episode_id + episode)
                episode_seeds.append(episode_seed)
                rewards.append(float(reward))
                terminated_flags.append(bool(terminated))
                truncated_flags.append(bool(truncated))

                observation = next_observation
                episode_return += float(reward)
                episode_steps += 1
                done = terminated or truncated
                if step_delay:
                    time.sleep(step_delay)

            if requested_quit:
                print("Grabacion interrumpida por el usuario.")
                break

            if finish_episode and episode_steps == 0:
                print("Episodio terminado sin transiciones grabadas.")
                continue

            print(
                f"Episodio {episode + 1}/{episodes}: "
                f"retorno={episode_return:.1f}, pasos={episode_steps}"
            )
    finally:
        env.close()

    if not observations:
        raise ValueError(
            "No se grabaron transiciones; no se ha creado un dataset."
        )

    new_data = {
        "observations": np.asarray(observations, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "episode_ids": np.asarray(episode_ids, dtype=np.int64),
        "episode_seeds": np.asarray(episode_seeds, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminated": np.asarray(terminated_flags, dtype=np.bool_),
        "truncated": np.asarray(truncated_flags, dtype=np.bool_),
    }
    if existing is not None:
        new_data = {
            field: np.concatenate((existing[field], new_data[field]))
            for field in new_data
        }

    save_demonstrations(output, new_data, overwrite=append)
    print(f"Dataset guardado: {output} ({len(actions)} transiciones nuevas).")
    action_counts = np.bincount(
        np.asarray(actions, dtype=np.int64),
        minlength=4,
    )
    print(
        "Acciones nuevas (no-op, izquierda, motor principal, derecha): "
        + ", ".join(str(int(count)) for count in action_counts)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--output", default="data/demonstrations.npz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-wind", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.05,
        help="Pausa en segundos entre pasos para facilitar el control.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Agrega los episodios al dataset existente.",
    )
    args = parser.parse_args()
    if (
        args.episodes < 1
        or args.max_episode_steps < 1
        or args.seed < 0
        or not math.isfinite(args.step_delay)
        or args.step_delay < 0
    ):
        parser.error(
            "--episodes y --max-episode-steps deben ser positivos; "
            "--seed y --step-delay no pueden ser negativos, "
            "y --step-delay debe ser finito."
        )

    record(
        args.episodes,
        args.output,
        args.seed,
        args.enable_wind,
        args.max_episode_steps,
        args.append,
        args.step_delay,
    )


if __name__ == "__main__":
    main()
