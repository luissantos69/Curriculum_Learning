import jax
import jax.numpy as jnp
import optax

from flax import linen as nn
from flax.training.train_state import TrainState
import optax
from typing import Sequence, Any, Tuple, Dict
PyTree = Any

# TODO: This module needs to be properly implemented: 
## There are 2 loss_fn (rename to mseloss_fn) with different args -> adjust to SPL format

def loss_fn(params, apply_fn, batch, v_star=None, is_don=False):
    """
        Loss function for the model with correct modification for SPL. 

    Args:
        params: The model parameters.
        apply_fn: The model's apply function.
        batch: The input batch of data.
        v_star: The importance weights for the samples.
        is_don: Whether the model is in DoN mode.

    Returns:
        The computed loss.
    """

    if is_don:
        (x, xt), y = batch
        y_pred = apply_fn({'params': params}, x, xt)
    else:
        x, y = batch
        y_pred = apply_fn(params, x)

    if v_star is not None:
        return jnp.mean(get_loss_vector(y, y_pred, is_don) * v_star)
    else:
        return jnp.mean(get_loss_vector(y, y_pred, is_don))


def SPL_train_step_DON(state: TrainState, 
                       apply_fn, 
                       batch, 
                       iteration, 
                       batch_idx, loss_memory,
                       config):
    """ 
    Perform a training step for the DoN model using SPL CL. 
    Args:
        state: The current training state.
        apply_fn: The model's apply function.
        batch: The input batch of data.
        iteration: The current training iteration.
    """ 
    IS_DON = config.curriculum.is_don
    if IS_DON:
        y_pred_g = apply_fn({'params': state.params}, 
                            batch[0][0], 
                            batch[0][1]) 
    else: 
        y_pred_g = apply_fn(state.params, batch[0])

    # Compute the local (mini-batch) loss vector 
    loss_vector = get_loss_vector(batch[1], 
                                  y_pred_g, 
                                  is_don=IS_DON)
    
    # Update the global loss memory using moving average scheme:
    beta = config.curriculum.params.get('moving_average', 0.9)
    old_mem = loss_memory[batch_idx]
    new_mem = jnp.where(
        jnp.isinf(old_mem),
        loss_vector,
        beta * old_mem + (1 - beta) * loss_vector
    )

    loss_memory = loss_memory.at[batch_idx].set(new_mem)

    # Compute the importance weights for the mini-batch
    lambda_t = update_expertise(iteration, config)
    v_batch = jnp.clip(1.0 - loss_memory[batch_idx] / lambda_t, 
                       a_min=0.0) 
    # v_batch = jnp.ones_like(loss_vector)
    # if loss_memory[batch_idx] > lambda_t: v_batch = 0.
    v_batch = jnp.where(loss_vector > lambda_t, 0.0, v_batch)

    # Compute weighted loss for the mini-batch and gradients:
    L_mod = jnp.mean(v_batch * loss_vector)
    grads = jax.grad(lambda p: jnp.mean(loss_fn(p, 
                                                apply_fn, 
                                                batch,
                                                v_batch, 
                                                is_don=IS_DON)))(state.params)
    
    # Apply gradients to update the model parameters:   
    state = state.apply_gradients(grads=grads)
    new_params = state.params

    return new_params, state, \
        loss_memory, L_mod, lambda_t, \
        v_batch, batch_idx, [batch[0], batch[1]]


def get_loss_vector(y_true, y_pred, is_don=False):
    """
        Compute the loss vector for linear regression
    
    """
    # TODO -> Fix it... I believe that it can be generalized without the flag is_don.
    if is_don is False:
        if y_true.ndim > 1:
            y_true = y_true.flatten()
        if y_pred.ndim > 1:
            y_pred = y_pred.flatten()
        
        return (y_true - y_pred) ** 2
    
    else:
        # y shape (N_samples, N_out_sensors)
        mse = (y_true - y_pred) ** 2  # (N_samples, N_out_sensors)
        return mse.mean(axis=1) # (N_samples,)


def update_expertise(iter, config):
    """
        Update the expertise vector based on the loss vector and v_star.
    """
    T_g = config.curriculum.params.final_percent
    exp_0 = config.curriculum.params.expertise_0
    lambda_evolution = config.curriculum.params.get('lambda_evolution', 'linear')

    if lambda_evolution == 'linear':
        lambda_t = exp_0 + iter * (1-exp_0)/T_g 
    elif lambda_evolution == 'exponential':
        lambda_t = exp_0 * (1 - iter / T_g)
    elif lambda_evolution == 'root-p':
        p = config.curriculum.params.get('p', 2)
        lambda_t = jnp.sqrt(exp_0**p + (1-exp_0**p)*iter/T_g) 
    else:
        raise ValueError(f"Unknown lambda_evolution: {lambda_evolution}")

    lambda_t = jnp.minimum(1., lambda_t)

    return lambda_t


def get_vstar(loss_vector, expertise, config):
    """
    Compute the v_star vector based on the loss vector and expertise.
    
    Args: 
        loss_vector: The vector of losses for each sample.
        expertise: The current expertise level.
        config: Configuration object containing dataset parameters.

    Returns:
        v_star: The computed v_star vector.
    """
    # TODO -> The next line is dependent on the v_star definition method, adjust it!
    # This is a simple case (linear, but should be generalized for other cases)
    v_star = jnp.ones_like(loss_vector) - loss_vector / (expertise + 1e-8)
    n_samples = config.dataset.num_samples
    
    ## Replace the hardest weights by zero to unconsider those values:
    v_star = jnp.where(jnp.arange(n_samples) < expertise, 
                       v_star, 
                       0.0)

    return v_star