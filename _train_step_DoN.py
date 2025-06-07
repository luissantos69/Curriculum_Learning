import jax
import jax.numpy as jnp
import optax

from flax import linen as nn
from flax.training.train_state import TrainState
import optax
from typing import Sequence, Any, Tuple, Dict
PyTree = Any

def create_train_state(rng: jax.random.PRNGKey, 
                       branch_dummy: jnp.array,
                       trunk_dummy: jnp.array, 
                       lr: str,
                       model: nn.Module) -> TrainState:
    
    init_rng, rng = jax.random.split(rng)
    variables = model.init({"params": init_rng}, 
                           branch_dummy, 
                           trunk_dummy)
    
    optimizer = optax.adamw(learning_rate = 0.0001)
    params = variables.pop("params")
    state = TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer)
    return state


def loss_fn(params: PyTree,
            apply_fn: nn.Module,
            x_branch: jnp.array,
            x_trunk: jnp.array,
            y: jnp.array) -> Tuple[float, PyTree]:
    
    # Forward pass
    pred = apply_fn({'params': params}, 
                    x_branch, 
                    x_trunk)
    
    # Compute loss
    loss = jnp.mean((pred - y)**2)
    
    return loss, pred


def train_step(state: TrainState,
               apply_fn, 
               batch):
                #   x_branch: jnp.array,
                #   x_trunk: jnp.array,
                #   y: jnp.array) -> Tuple[TrainState, float]:
    
    (s, x), y = batch

    # print(x_branch.shape, x_trunk.shape, y.shape)
    
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, _), grads = grad_fn(state.params, 
                               state.apply_fn, 
                               s, 
                               x, 
                               y)
    
    new_state = state.apply_gradients(grads=grads)
    metrics = loss
   
    return new_state.params, new_state, metrics