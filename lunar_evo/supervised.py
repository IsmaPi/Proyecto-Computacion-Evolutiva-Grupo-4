"""Aprendizaje por imitacion supervisado con backpropagation y Adam."""

import numpy as np

from lunar_evo.network import (
    ACTIVATIONS,
    N_ACTIONS,
    OBS_DIM,
    init_weights,
    layer_sizes,
    n_params,
    unflatten,
)


def _validate_training_data(observations, actions, episode_ids):
    observations = np.asarray(observations, dtype=np.float64)
    actions = np.asarray(actions)
    episode_ids = np.asarray(episode_ids)

    if observations.ndim != 2 or observations.shape[1] != OBS_DIM:
        raise ValueError(f"observations debe tener forma (N, {OBS_DIM}).")
    n = len(observations)
    if n == 0 or actions.shape != (n,) or episode_ids.shape != (n,):
        raise ValueError("Observaciones, acciones y episodios deben alinearse.")
    if not np.isfinite(observations).all():
        raise ValueError("Las observaciones deben ser finitas.")
    if not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("Las acciones deben ser enteros.")
    if np.any((actions < 0) | (actions >= N_ACTIONS)):
        raise ValueError(f"Las acciones deben estar entre 0 y {N_ACTIONS - 1}.")
    if not np.issubdtype(episode_ids.dtype, np.integer):
        raise ValueError("Los identificadores de episodio deben ser enteros.")
    if len(np.unique(episode_ids)) < 2:
        raise ValueError(
            "Se necesitan al menos dos episodios para separar "
            "entrenamiento y validacion."
        )
    return observations, actions.astype(np.int64), episode_ids


def _forward(observations, weights, hidden):
    activations = [observations]
    preactivations = []
    layer_weights = unflatten(weights, hidden)
    x = observations

    for index, (matrix, bias) in enumerate(layer_weights):
        x = x @ matrix + bias
        preactivations.append(x)
        if index < len(hidden):
            x = ACTIVATIONS[hidden[index][1]](x)
        activations.append(x)

    return x, activations, preactivations, layer_weights


def _loss_and_accuracy(observations, actions, weights, hidden):
    logits, _, _, _ = _forward(observations, weights, hidden)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_normalizer = np.log(np.exp(shifted).sum(axis=1))
    losses = log_normalizer - shifted[np.arange(len(actions)), actions]
    accuracy = np.mean(np.argmax(logits, axis=1) == actions)
    return float(losses.mean()), float(accuracy)


def rank_episode_weights(episode_returns, min_weight=0.5, max_weight=3.0):
    """Asigna pesos por rango de retorno, promediando los empates."""
    returns = np.asarray(episode_returns, dtype=np.float64)
    if returns.ndim != 1 or len(returns) == 0:
        raise ValueError("Se necesita al menos un retorno por episodio.")
    if not np.isfinite(returns).all():
        raise ValueError("Los retornos deben ser finitos.")
    if (
        not np.isfinite(min_weight)
        or not np.isfinite(max_weight)
        or min_weight <= 0
        or max_weight < min_weight
    ):
        raise ValueError("Los limites de peso deben ser finitos y positivos.")
    if len(returns) == 1:
        return np.ones(1, dtype=np.float64)

    _, inverse, counts = np.unique(
        returns,
        return_inverse=True,
        return_counts=True,
    )
    starts = np.cumsum(np.r_[0, counts[:-1]])
    midranks = starts + (counts - 1) / 2
    percentiles = midranks[inverse] / (len(returns) - 1)
    return min_weight + percentiles * (max_weight - min_weight)


def train_behavior_cloning(
    observations,
    actions,
    episode_ids,
    hidden,
    rng,
    epochs=100,
    batch_size=64,
    learning_rate=1e-3,
    validation_fraction=0.2,
    rewards=None,
):
    """Entrena una politica neuronal para imitar las acciones demostradas.

    La validacion se separa por episodios completos para evitar que fotogramas
    correlacionados de un mismo vuelo aparezcan en ambos conjuntos.
    """
    observations, actions, episode_ids = _validate_training_data(
        observations,
        actions,
        episode_ids,
    )
    if rewards is not None:
        rewards = np.asarray(rewards, dtype=np.float64)
        if rewards.shape != episode_ids.shape:
            raise ValueError("rewards debe contener un valor por transicion.")
        if not np.isfinite(rewards).all():
            raise ValueError("rewards debe contener valores finitos.")
    if not hidden:
        raise ValueError("La arquitectura debe tener al menos una capa oculta.")
    if any(
        not isinstance(layer, (list, tuple))
        or len(layer) != 2
        or not isinstance(layer[0], int)
        or layer[0] < 1
        or layer[1] not in ACTIVATIONS
        for layer in hidden
    ):
        raise ValueError("Cada capa debe ser [neuronas, 'relu'|'tanh'].")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs y batch_size deben ser positivos.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate debe ser positivo y finito.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction debe pertenecer a (0, 1).")

    episodes = np.unique(episode_ids)
    shuffled_episodes = rng.permutation(episodes)
    n_validation = min(
        len(episodes) - 1,
        max(1, int(round(len(episodes) * validation_fraction))),
    )
    validation_episodes = shuffled_episodes[:n_validation]
    training_episodes = shuffled_episodes[n_validation:]
    training_mask = np.isin(episode_ids, training_episodes)
    validation_mask = np.isin(episode_ids, validation_episodes)
    train_x, train_y = observations[training_mask], actions[training_mask]
    train_sample_weights = np.ones(len(train_y), dtype=np.float64)
    training_episode_report = []
    if rewards is not None:
        episode_returns = {
            int(episode_id): float(rewards[episode_ids == episode_id].sum())
            for episode_id in episodes
        }
        returns_for_ranking = [
            episode_returns[int(episode_id)]
            for episode_id in training_episodes
        ]
        episode_weights = rank_episode_weights(returns_for_ranking)
        sample_weights = np.ones(len(episode_ids), dtype=np.float64)
        for episode_id, weight in zip(
            training_episodes,
            episode_weights,
        ):
            episode_mask = (
                training_mask
                & (episode_ids == episode_id)
            )
            sample_weights[episode_mask] = (
                weight / np.count_nonzero(episode_mask)
            )
            training_episode_report.append({
                "episode_id": int(episode_id),
                "return": episode_returns[int(episode_id)],
                "weight": float(weight),
                "transitions": int(np.count_nonzero(episode_mask)),
            })
        train_sample_weights = sample_weights[training_mask]
        train_sample_weights *= (
            len(train_sample_weights) / train_sample_weights.sum()
        )

    validation_x = observations[validation_mask]
    validation_y = actions[validation_mask]

    weights = init_weights(hidden, rng).astype(np.float64)
    if len(weights) != n_params(hidden) or layer_sizes(hidden)[0] != OBS_DIM:
        raise ValueError("La arquitectura no es compatible con LunarLander.")

    first_moment = np.zeros_like(weights)
    second_moment = np.zeros_like(weights)
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    step = 0
    history = []
    best_validation_loss = np.inf
    best_weights = weights.copy()

    for _ in range(epochs):
        order = rng.permutation(len(train_y))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch_x, batch_y = train_x[indices], train_y[indices]
            logits, activations, preactivations, layer_weights = _forward(
                batch_x,
                weights,
                hidden,
            )
            shifted = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            delta = probabilities
            delta[np.arange(len(batch_y)), batch_y] -= 1.0
            batch_weights = train_sample_weights[indices]
            delta *= (batch_weights / len(batch_y))[:, None]

            gradients = [None] * len(layer_weights)
            for layer_index in range(len(layer_weights) - 1, -1, -1):
                matrix, _ = layer_weights[layer_index]
                gradients[layer_index] = (
                    activations[layer_index].T @ delta,
                    delta.sum(axis=0),
                )
                if layer_index > 0:
                    delta = delta @ matrix.T
                    activation_name = hidden[layer_index - 1][1]
                    previous_output = activations[layer_index]
                    if activation_name == "tanh":
                        delta *= 1.0 - previous_output ** 2
                    else:
                        delta *= preactivations[layer_index - 1] > 0

            flat_gradient = np.concatenate([
                part.ravel()
                for gradient in gradients
                for part in gradient
            ])
            step += 1
            first_moment *= beta1
            first_moment += (1.0 - beta1) * flat_gradient
            second_moment *= beta2
            second_moment += (1.0 - beta2) * flat_gradient ** 2
            corrected_first = first_moment / (1.0 - beta1 ** step)
            corrected_second = second_moment / (1.0 - beta2 ** step)
            weights -= (
                learning_rate
                * corrected_first
                / (np.sqrt(corrected_second) + epsilon)
            )

        train_loss, train_accuracy = _loss_and_accuracy(
            train_x,
            train_y,
            weights,
            hidden,
        )
        validation_loss, validation_accuracy = _loss_and_accuracy(
            validation_x,
            validation_y,
            weights,
            hidden,
        )
        history.append({
            "epoch": len(history) + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        })
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_weights = weights.copy()

    return best_weights, {
        "history": history,
        "training_episodes": training_episodes.astype(int).tolist(),
        "validation_episodes": validation_episodes.astype(int).tolist(),
        "best_validation_loss": float(best_validation_loss),
        "episode_weighting": (
            "return_rank" if rewards is not None else "uniform"
        ),
        "training_episode_weights": training_episode_report,
    }
