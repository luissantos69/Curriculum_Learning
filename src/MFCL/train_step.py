import jax
import jax.numpy as jnp
import optax

from flax.training.train_state import TrainState
import optax

def loss_fn(params, apply_fn, batch):
    x, y = batch
    preds = apply_fn(params, x)
    return jnp.mean((preds - y) ** 2)

def train_step(state, apply_fn, batch):
    loss, grads = jax.value_and_grad(loss_fn)(state.params, apply_fn, batch)
    state = state.apply_gradients(grads=grads)
    params = state.params
    return params, state, loss
