import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from typing import Tuple, Any

PyTree = Any


def _predict(params: PyTree, apply_fn, 
             batch: Tuple, is_don: bool) -> jnp.ndarray:
    """
    Predict the output of the model given the parameters and input batch.
    
    Args:
        params: The model parameters.
        apply_fn: The model's apply function.
        batch: The input batch of data.
        is_don: Whether the model is in DoN mode.
    
    Returns:
        The predicted output of the model.
    """
    if is_don:
        (x, xt), _ = batch
        return apply_fn({'params': params}, x, xt)
    (x, _), _ = batch
    return apply_fn({'params': params}, x)


def loss_fn(params: PyTree, apply_fn, 
            batch: Tuple, is_don: bool) -> jnp.ndarray:
    y_pred = _predict(params, apply_fn, batch, is_don)
    _, y = batch
    return jnp.mean((y_pred - y) ** 2)


def train_step(state: TrainState, apply_fn, 
               batch: Tuple, 
               is_don: bool) -> Tuple[PyTree, TrainState, jnp.ndarray]:
    """
    Perform a training step for the model considering
    predefined curriculum learning strategies.

    Args:
        state: The current training state.
        apply_fn: The model's apply function.
        batch: The input batch of data.
        is_don: Whether the model is in DoN mode.
    Returns:
        A tuple containing the updated parameters, the updated training 
        state, and the computed loss.
    """
    
    loss, grads = jax.value_and_grad(loss_fn)(state.params, 
                                              apply_fn, 
                                              batch, is_don)
    state = state.apply_gradients(grads=grads)
    return state.params, state, loss


def get_loss_vector(y_true: jnp.ndarray, 
                    y_pred: jnp.ndarray, 
                    is_don=False) -> jnp.ndarray:
    """
    Compute the vector of losses for each sample.

    Args:
        y_true: The true values.
        y_pred: The predicted values.
        is_don: A boolean indicating whether to use the DoN format.

    Returns:
        loss_vector: The vector of losses for each sample.
    """
    if is_don is False:
        if y_true.ndim > 1:
            y_true = y_true.flatten()
        if y_pred.ndim > 1:
            y_pred = y_pred.flatten()
        return (y_true - y_pred) ** 2
    else:
        mse = (y_true - y_pred) ** 2
        return mse.mean(axis=1)


def update_expertise(iteration: int, config) -> float:
    """
    Update the expertise level based on the current iteration.

    Args:
        iteration: The current iteration.
        config: The configuration object.

    Returns:
        The updated expertise level (age parameter lambda_t).
    """
    # TODO verificar relação entre este metodo e o dentro do TrainingScheduler do Curriculum
    # Estes caras aqui são esquemas continuos diferente do BS e OP que são discretos. 
    # Talvez seja melhor unificar os dois esquemas.
    T_g = config.curriculum.params.t_end
    exp_0 = config.curriculum.params.initial_rate
    lambda_evolution = config.curriculum.curriculum_rule

    if lambda_evolution == 'linear':
        lambda_t = exp_0 + iteration * (1.0 - exp_0) / T_g
    # elif lambda_evolution == 'exponential':
    #     lambda_t = exp_0 * (1 - iteration / T_g)
    # elif lambda_evolution == 'root-p':
    #     p = config.curriculum.params.root_p
    #     lambda_t = jnp.sqrt(exp_0 ** p + (1 - exp_0 ** p) * iteration / T_g)
    else:
        raise ValueError(f"Unknown lambda_evolution: {lambda_evolution}")

    return jnp.minimum(1., lambda_t)


def SPL_train_step(state: TrainState, apply_fn, batch: Tuple,
                   iteration: int, 
                   config) -> Tuple[PyTree, TrainState, 
                                    jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Full-batch SPL training step.

    Computes losses for ALL samples, calculates dynamic weights v* based on
    the chosen pacing scheme (discrete or continuous), and updates parameters
    using the weighted loss.

    Args:
        state: The current training state.
        apply_fn: The model's apply function.
        batch: Full training data ((x_branch, x_trunk), y).
        iteration: Current iteration number.
        config: Configuration object.

    Returns:
        A tuple containing:
        - Updated model parameters
        - Updated training state
        - Computed weighted loss (L_mod)
        - Weight vector v_star for all samples
        - Lambda_t (age parameter threshold)
    """
    is_don = config.curriculum.is_don

    # 1. Compute predictions for ALL samples
    y_pred = _predict(state.params, apply_fn, batch, is_don)
    _, y = batch

    # 2. Compute loss vector (one per sample)
    loss_vector = get_loss_vector(y, y_pred, is_don)
    n_samples = loss_vector.shape[0]

    # 3. Compute age parameter and lambda_t (threshold at percentile)
    ageParam = update_expertise(iteration, config)
    nSelected = jnp.maximum(1, jnp.int32(ageParam * n_samples))
    sorted_losses = jnp.sort(loss_vector)
    lambda_t = sorted_losses[nSelected - 1]

    # 4. Compute weights v* based on pacing scheme
    pacing = config.curriculum.params.pacing
    if pacing == 'hard':
        # Hard scheme: v_i = 1 if L_i <= lambda_t, 0 otherwise
        v_star = jnp.where(loss_vector <= lambda_t, 1.0, 0.0)
    elif pacing == 'soft-linear':
        # Continuous (linear) scheme: v_i = max(0, 1 - L_i / lambda_t)
        v_star = jnp.clip(1.0 - loss_vector / (lambda_t + 1e-8), a_min=0.0)
        # Ensure samples above threshold get weight 0
        v_star = jnp.where(loss_vector > lambda_t, 0.0, v_star)
    else:
        # TODO -> Implement other regularizer schemes
        raise ValueError(f"Unknown pacing scheme: {pacing}")

    # 5. Compute weighted loss and update parameters
    # v_star is treated as constant during gradient calculation (alternating step)
    def _loss_fn(params):
        preds = _predict(params, apply_fn, batch, is_don)
        losses = get_loss_vector(y, preds, is_don)
        return jnp.mean(jax.lax.stop_gradient(v_star) * losses)

    L_mod, grads = jax.value_and_grad(_loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)

    return state.params, state, L_mod, v_star, lambda_t
