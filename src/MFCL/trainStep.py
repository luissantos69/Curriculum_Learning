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


def loss_fn_spl(params: PyTree, apply_fn, 
                batch: Tuple, v_star: jnp.ndarray, 
                is_don: bool) -> jnp.ndarray:
    y_pred = _predict(params, apply_fn, batch, is_don)
    _, y = batch
    loss_vector = get_loss_vector(y, y_pred, is_don)
    return jnp.mean(loss_vector * v_star)


def SPL_train_step(state: TrainState, apply_fn, batch: Tuple,
                   iteration: int, batch_idx: jnp.ndarray, 
                   loss_memory: jnp.ndarray, 
                   config) -> Tuple[PyTree, TrainState, 
                                    jnp.ndarray, jnp.ndarray, float, 
                                    jnp.ndarray, jnp.ndarray, Tuple]:

    is_don = config.curriculum.is_don
    y_pred_g = _predict(state.params, apply_fn, batch, is_don)
    _, y = batch
    local_loss_vector = get_loss_vector(y, y_pred_g, is_don)

    # TODO document this moving average scheme for loss memory update:
    beta = config.curriculum.params.moving_average
    local_old_loss = loss_memory[batch_idx]
    adjusted_loss = beta * local_old_loss + (1 - beta) * local_loss_vector
    local_new_loss = jnp.where(jnp.isinf(local_old_loss),
                              local_loss_vector,
                              adjusted_loss)
    loss_memory = loss_memory.at[batch_idx].set(local_new_loss)

    # Alternating optimization strategy:
    # Get lambda(t); Compute v_star {esquema discreto};
    # Computa a loss modificada (L_star) ponderada por v_star;
    # Computa dL_star/dw e atualiza w com base em L_star

    # 3. Schedule age parameter (lambda_t) and compute SPL soft weights v_star
    # Soft weighting regularizer scheme: v_i* = max(0, min(1, 1 - L_i / lambda_t))
    # LET'S USE A NOMINAL STRATEGY, WHICH MEANS LAMBDA_T IS [0, 1), 
    # AND WILL DEFINE THE NUMBER OF SAMPLES TO BE USED IN THE CURRENT BATCH.
    ageParam = update_expertise(iteration, config) # mesmo que a expertise do predefinido
    nSelectedSamples = ageParam * config.training.batch_size
    # Aqui pode entrar o batch size e fazer o sort por iteração; Assim como também
    # se pode pegar o global (loss_memory -> ageParam * total_samples) e pegar 
    # lambda_t = sort(loss_memory)[n_selected_samples - 1] e fazer o sort global.
    lambda_t = jnp.sort(local_new_loss)[jnp.int4(nSelectedSamples - 1)] 
    # HARD SCHEME:
    v_batch = jnp.where(local_new_loss > lambda_t, 0.0, 1.0) # Hard scheme
    # LINEAR SCHEME:
    # v_batch = jnp.clip(1.0 - local_new_loss / lambda_t, a_min=0.0)
    # v_batch = jnp.where(local_new_loss > lambda_t, 0.0, v_batch) # Linear scheme
    
    # 4. Compute weighted loss and update parameters
    # v_batch is treated as constant during gradient calculation wrt params (alternating step)
    def _loss_fn(params):
        preds = _predict(params, apply_fn, batch, is_don)
        losses = get_loss_vector(y, preds, is_don)
        return jnp.mean(jax.lax.stop_gradient(v_batch) * losses)
    
    L_mod, grads = jax.value_and_grad(_loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return (
        state.params, 
        state, 
        loss_memory, 
        L_mod, 
        nSelectedSamples, 
        v_batch, 
        batch_idx, 
        [batch[0], batch[1]]
    )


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
        The updated expertise level.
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


def get_vstar(loss_vector, expertise: int, config) -> float:
    v_star = jnp.ones_like(loss_vector) - loss_vector / (expertise + 1e-8)
    n_samples = config.dataset.num_samples
    if isinstance(n_samples, list):
        n_samples = sum(n_samples)
    v_star = jnp.where(jnp.arange(n_samples) < expertise, v_star, 0.0)
    return v_star
