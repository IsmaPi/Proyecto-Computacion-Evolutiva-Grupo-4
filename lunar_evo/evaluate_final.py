"""Compara políticas ya entrenadas en las semillas de test reservadas."""

import argparse
import json
from pathlib import Path

from lunar_evo.analysis import final_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models",
        nargs="+",
        help="Dos o más resultados JSON de ejecución o modelos NPZ.",
    )
    parser.add_argument(
        "--wind",
        action="store_true",
        help="Evalúa todas las políticas con viento.",
    )
    parser.add_argument(
        "--output",
        help="Guarda el informe JSON en esta ruta.",
    )
    args = parser.parse_args(argv)

    if len(args.models) < 2:
        parser.error("Indica al menos dos modelos para compararlos.")

    paths = [Path(model) for model in args.models]
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        parser.error("No repitas la misma ruta de modelo.")

    output = Path(args.output) if args.output else None
    if output is not None and output.resolve() in set(resolved):
        parser.error("La salida no puede sobrescribir uno de los modelos.")

    report = final_evaluation(
        {str(path): path for path in paths},
        wind=args.wind,
    )
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
