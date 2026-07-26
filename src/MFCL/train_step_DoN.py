import jax
import jax.numpy as jnp
import optax

from flax import linen as nn
from flax.training.train_state import TrainState
import optax
from typing import Sequence, Any, Tuple, Dict
PyTree = Any


def loss_fn(params: PyTree,
            apply_fn: nn.Module,
            batch: Tuple[jnp.array, jnp.array, jnp.array]
        ) -> Tuple[float, PyTree]:
    """
    Compute the mean squared error loss for the DoN model.

    Args:
        params: The model parameters.
        apply_fn: The model's apply function.
        batch: The input batch of data.

    Returns:
        The computed loss and predictions.
    """
    # Forward pass
    (x_branch, x_trunk), y = batch
    pred = apply_fn({'params': params}, x_branch, x_trunk)
    # Compute loss
    loss = jnp.mean((pred - y)**2)    
    return loss, pred


def train_step(state: TrainState, apply_fn, 
               batch: Tuple[jnp.array, jnp.array, jnp.array]
            ) -> Tuple[jnp.ndarray, TrainState, float]:
    """
    Perform a single training step for the DeepONet model.

    Args:
        state: The current training state.
        apply_fn: The model's apply function.
        batch: The input batch of data.

    """
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, _), grads = grad_fn(state.params, 
                               apply_fn, 
                               batch)
    
    new_state = state.apply_gradients(grads=grads)
    metrics = loss
   
    return new_state.params, new_state, metrics