import jax
import jax.numpy as jnp
import optax

from flax import linen as nn
from flax.training.train_state import TrainState
import optax
from typing import Sequence, Any, Tuple, Dict
PyTree = Any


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
                       config):
    """ 
    Perform a training step for the DoN model using SPL CL. 
    Args:
        state: The current training state.
        apply_fn: The model's apply function.
        batch: The input batch of data.
        iteration: The current training iteration.
    """
    # TODO -> Make IS_DON, N_SAMPLES, N_EPOCHS - global 
    IS_DON = config['curriculum']['is_don']
    if IS_DON:
        y_pred_g = apply_fn({'params': state.params}, 
                            batch[0][0], 
                            batch[0][1]) 
    else: 
        y_pred_g = apply_fn(state.params, batch[0])

    # TODO -> put is_don in the config file 
    loss_vector = get_loss_vector(batch[1], 
                                  y_pred_g, 
                                  is_don=IS_DON)

    # Required terms for SPL:
    lambda_t = update_expertise(iteration, config)
    ids = jnp.argsort(loss_vector)
    ## Get v_star already  considering the sorted loss:
    v_star = get_vstar(loss_vector[ids], lambda_t, config)
        
    # Compute local update of w considering easiest samples:
    if IS_DON:
        batchNew = ((batch[0][0][ids], batch[0][1]), batch[1][ids])
    else:
        batchNew = (batch[0][ids], batch[1][ids])

    local_loss, grads = jax.value_and_grad(loss_fn)(state.params, 
                                                    apply_fn, 
                                                    batchNew, 
                                                    v_star=v_star,
                                                    is_don=IS_DON) 


    if IS_DON:
        y_preds_local = apply_fn({'params': state.params}, batchNew[0][0], batchNew[0][1])
    else:
        y_preds_local = apply_fn(state.params, batchNew[0])
        
    state = state.apply_gradients(grads=grads)
    new_params = state.params
    global_loss = jnp.mean(loss_vector)
    return new_params, state, global_loss, local_loss, lambda_t, v_star, ids, [batchNew[0], y_preds_local]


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

    expertise_0 = config['curriculum']['params']['expertise_0']
    FINAL_PERCENT = config['curriculum']['params']['final_percent']
    n_samples = config['dataset']['num_samples']
    n_epochs = config['training']['num_epochs']
    lambda_t = expertise_0 + iter * (n_samples - expertise_0) 
    lambda_t = lambda_t / (FINAL_PERCENT*n_epochs) 
    lambda_t = jnp.minimum(100., lambda_t)
    return lambda_t


def get_vstar(loss_vector, expertise, config):
    """
        Compute the v_star vector based on the loss vector and expertise."""
    # TODO -> The next line is dependent on the v_star definition method, adjust it!
    # Este é um caso (linear, mas deve ser generalizado)
    v_star = jnp.ones_like(loss_vector) - loss_vector / (expertise + 1e-8)
    n_samples = config['dataset']['num_samples']
    
    ## Replace the hardest weights by zero to unconsider those values:
    v_star = jnp.where(jnp.arange(n_samples) < expertise, 
                       v_star, 
                       0.0)

    return v_star
