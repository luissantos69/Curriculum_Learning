import jax
import jax.numpy as jnp
import optax

from flax.training.train_state import TrainState
import optax

def create_train_state(rng, model, learning_rate, example_input):
    params = model.init(rng, example_input)
    tx = optax.adamw(learning_rate)
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)

def create_optimizer(lr):
    return optax.adamw(lr)

def loss_fn(params, apply_fn, batch):
    x, y = batch
    preds = apply_fn(params, x)
    return jnp.mean((preds - y) ** 2)

def train_step(state, apply_fn, batch):
    loss, grads = jax.value_and_grad(loss_fn)(state.params, apply_fn, batch)
    state = state.apply_gradients(grads=grads)
    params = state.params
    return params, state, loss
