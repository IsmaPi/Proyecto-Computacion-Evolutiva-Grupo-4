"""Entrena por backpropagation una politica a partir de demostraciones."""

import argparse

import numpy as np

from lunar_evo.cli_utils import parse_hidden
from lunar_evo.demonstrations import load_demonstrations
from lunar_evo.persistence import save_policy
from lunar_evo.supervised import train_behavior_cloning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/demonstrations.npz")
    parser.add_argument("--output", default="models/behavior_cloning.npz")
    parser.add_argument("--hidden", default="16:tanh")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error(
            "--epochs y --batch-size deben ser positivos; "
            "--seed no puede ser negativo."
        )

    try:
        hidden = parse_hidden(args.hidden)
    except ValueError as exc:
        parser.error(str(exc))

    dataset = load_demonstrations(args.data)
    weights, training_report = train_behavior_cloning(
        dataset["observations"],
        dataset["actions"],
        dataset["episode_ids"],
        hidden,
        np.random.default_rng(args.seed),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        rewards=dataset["rewards"],
    )
    save_policy(
        args.output,
        weights,
        hidden,
        {
            "method": "behavior_cloning",
            "dataset": args.data,
            "seed": args.seed,
            "epochs": args.epochs,
            "training": training_report,
        },
    )
    best = training_report["history"][
        int(np.argmin([
            row["validation_loss"]
            for row in training_report["history"]
        ]))
    ]
    print(
        f"Modelo guardado en {args.output}; "
        f"loss validacion={best['validation_loss']:.4f}, "
        f"accuracy validacion={best['validation_accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
