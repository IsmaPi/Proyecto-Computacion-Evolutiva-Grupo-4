"""Utilidades compartidas por los comandos del paquete."""


def parse_hidden(spec):
    """Convierte `16:tanh,8:relu` en una arquitectura de capas."""
    hidden = []
    for item in spec.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            raise ValueError(
                "La arquitectura debe tener formato 16:tanh,8:relu."
            )
        try:
            neurons = int(parts[0])
        except ValueError as exc:
            raise ValueError(
                f"Numero de neuronas no valido: {parts[0]}"
            ) from exc
        activation = parts[1].lower()
        if neurons < 1 or activation not in {"relu", "tanh"}:
            raise ValueError(
                "Cada capa requiere neuronas positivas y activacion relu/tanh."
            )
        hidden.append([neurons, activation])
    if not hidden:
        raise ValueError("La arquitectura debe tener al menos una capa.")
    return hidden
