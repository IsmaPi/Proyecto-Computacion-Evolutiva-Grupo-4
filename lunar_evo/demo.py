from lunar_evo.evaluation import episode_returns, make_env
from lunar_evo.experiments import DEFAULTS
from lunar_evo.persistence import load_policy

if __name__ == "__main__":
    weights, hidden, _ = load_policy("models/pggg_light_best.npz")
    env = make_env(DEFAULTS, render_mode="human")
    try:
        while True:
            print(episode_returns(weights, {**DEFAULTS, "hidden": hidden}, [9264077], env))
    except KeyboardInterrupt:
        env.close()
