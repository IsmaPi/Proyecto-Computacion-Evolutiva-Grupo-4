"""Ver jugar a una red: trayectoria, fotogramas y animación (para el notebook)."""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from lunar_evo.network import Policy


def play(weights, cfg, seed, frames_every=0):
    """Juega una partida. Devuelve un dict con el retorno, la trayectoria (x, y) y,
    si ``frames_every > 0``, un fotograma cada ``frames_every`` pasos."""
    env = gym.make(
        "LunarLander-v3",
        enable_wind=cfg["enable_wind"],
        max_episode_steps=cfg["max_episode_steps"],
        render_mode="rgb_array" if frames_every else None,
    )
    policy = Policy(weights, cfg["hidden"])
    obs, _ = env.reset(seed=int(seed))
    total, path, frames, done, step = 0.0, [obs[:2]], [], False, 0
    while not done:
        if frames_every and step % frames_every == 0:
            frames.append(env.render())
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        total += float(reward)
        path.append(obs[:2])
        done = terminated or truncated
        step += 1
    if frames_every:
        frames.append(env.render())
    env.close()
    return {"return": total, "steps": step, "path": np.array(path), "frames": frames}


def plot_trajectories(weights, cfg, seeds, ax=None, title=None):
    """Trayectoria de la nave (x, y) en varias partidas. La zona de aterrizaje es x en
    [-0.2, 0.2], y = 0."""
    ax = ax or plt.gca()
    for seed in seeds:
        ep = play(weights, cfg, seed)
        ax.plot(*ep["path"].T, lw=1.2, label=f"{seed}: {ep['return']:.0f}")
        ax.plot(*ep["path"][-1], "o", color="black", ms=3)
    ax.plot([-0.2, 0.2], [0, 0], color="green", lw=4, alpha=0.6)
    ax.set(xlim=(-1, 1), ylim=(-0.1, 1.6), xlabel="x", ylabel="altura")
    ax.legend(fontsize=7, title="escenario: retorno", title_fontsize=7)
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def filmstrip(weights, cfg, seed, n=6, title=None, cols=None):
    """``n`` fotogramas repartidos a lo largo de una partida, en filas de ``cols``
    (por defecto, todos en una fila)."""
    ep = play(weights, cfg, seed, frames_every=1)
    idx = np.linspace(0, len(ep["frames"]) - 1, n).astype(int)
    cols = cols or n
    rows = -(-n // cols)  # división hacia arriba
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 1.8 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        ax.imshow(ep["frames"][i][:340])  # recorta el suelo de debajo (la nave se posa en ~300)
        ax.set_title(f"paso {i}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title or f"escenario {seed}: retorno {ep['return']:.0f}", fontsize=10)
    fig.tight_layout()
    return fig


def animation_html(weights, cfg, seed, every=3):
    """Animación HTML de una partida (pesa unos MB en el notebook; usar con moderación)."""
    from matplotlib import animation

    frames = play(weights, cfg, seed, frames_every=every)["frames"]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.axis("off")
    im = ax.imshow(frames[0])
    anim = animation.FuncAnimation(fig, im.set_data, frames=frames, interval=60)
    plt.close(fig)
    return anim.to_jshtml()


def save_gif(weights, cfg, seed, path, every=2, scale=0.5, fps=25):
    """Guarda una partida como GIF (un fotograma cada ``every`` pasos, reducido a ``scale``).
    Devuelve el resultado de :func:`play` sin los fotogramas."""
    from pathlib import Path

    from PIL import Image, ImageDraw

    ep = play(weights, cfg, seed, frames_every=every)
    images = []
    for i, frame in enumerate(ep["frames"]):
        img = Image.fromarray(frame)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        ImageDraw.Draw(img).text(
            (4, 3), f"escenario {seed}  paso {min(i * every, ep['steps'])}", fill="white")
        images.append(img)
    last = images[-1]
    images += [last] * fps  # se queda un segundo en el final antes de repetir
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps),
                   loop=0, optimize=True)
    return {k: v for k, v in ep.items() if k != "frames"}
