import jax
import jax.numpy as jnp
import optax
import pytest
from flax.training.train_state import TrainState
from MFCL.trainStep import (
    train_step,
    loss_fn,
    get_loss_vector,
    update_expertise,
    SPL_train_step,
)


def make_state(model, *example_inputs):
    rng = jax.random.PRNGKey(0)
    variables = model.init({"params": rng}, *example_inputs)
    params = variables.pop("params")
    tx = optax.adamw(1e-3)
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def test_loss_fn_output():
    def dummy_apply(params, x):
        return x
    params = {}
    batch = ((jnp.ones((4, 3)), None), jnp.ones((4, 1)))
    loss = loss_fn(params, dummy_apply, batch, is_don=False)
    assert loss.shape == ()
    assert loss >= 0


def test_loss_fn_zero():
    def identity_apply(params, x):
        return x
    params = {}
    x = jnp.array([[1.0], [2.0], [3.0]])
    batch = ((x, None), x)
    loss = loss_fn(params, identity_apply, batch, is_don=False)
    assert jnp.isclose(loss, 0.0, atol=1e-7)


def test_loss_fn_don_output(dummy_model):
    params = jax.random.normal(jax.random.PRNGKey(0), ())
    def dummy_apply(params, x_branch, x_trunk):
        return jnp.ones((x_branch.shape[0], 1))
    params = {}
    x_branch = jnp.ones((4, 5))
    x_trunk = jnp.ones((4, 3))
    y = jnp.ones((4, 1))
    batch = ((x_branch, x_trunk), y)
    loss = loss_fn(params, dummy_apply, batch, is_don=True)
    assert loss.shape == ()
    assert loss >= 0


def test_train_step_state_updates(dummy_model):
    x = jnp.ones((4, 2))
    y = jnp.ones((4, 1))
    state = make_state(dummy_model, x)
    batch = ((x, None), y)
    new_params, new_state, loss = train_step(state, dummy_model.apply, batch, is_don=False)
    assert new_state is not state
    assert loss > 0


def test_train_step_loss_decreases(dummy_model):
    x = jnp.ones((4, 2))
    y = jnp.ones((4, 1))
    state = make_state(dummy_model, x)
    tx = optax.adamw(1e-2)
    variables = dummy_model.init(jax.random.PRNGKey(0), x)
    state = TrainState.create(apply_fn=dummy_model.apply, params=variables.pop("params"), tx=tx)
    batch = ((x, None), y)
    _, _, loss1 = train_step(state, dummy_model.apply, batch, is_don=False)
    for _ in range(50):
        _, state, loss1 = train_step(state, dummy_model.apply, batch, is_don=False)
    _, _, loss2 = train_step(state, dummy_model.apply, batch, is_don=False)
    assert loss2 < loss1


def test_train_step_don_output(don_model):
    branch_x = jnp.ones((4, 5))
    trunk_x = jnp.ones((4, 3))
    y = jnp.ones((4, 1))
    state = make_state(don_model, branch_x, trunk_x)
    batch = ((branch_x, trunk_x), y)
    new_params, new_state, loss = train_step(state, don_model.apply, batch, is_don=True)
    assert new_state is not state
    assert loss.shape == ()


# ---------------------------------------------------------------------------
# get_loss_vector
# ---------------------------------------------------------------------------
def test_get_loss_vector_non_don():
    y_true = jnp.array([[1.0], [2.0], [3.0]])
    y_pred = jnp.array([[1.0], [2.0], [5.0]])
    vec = get_loss_vector(y_true, y_pred, is_don=False)
    assert vec.shape == (3,)
    assert vec[0] == 0.0
    assert vec[2] == 4.0


def test_get_loss_vector_don():
    y_true = jnp.ones((4, 3))
    y_pred = jnp.ones((4, 3)) * 2.0
    vec = get_loss_vector(y_true, y_pred, is_don=True)
    assert vec.shape == (4,)
    assert jnp.allclose(vec, 1.0)


# ---------------------------------------------------------------------------
# update_expertise
# ---------------------------------------------------------------------------
def test_update_expertise_at_zero(spl_config):
    lambda_t = update_expertise(0, spl_config)
    assert lambda_t == spl_config.curriculum.params.initial_rate


def test_update_expertise_clamped_to_one(spl_config):
    lambda_t = update_expertise(1000, spl_config)
    assert lambda_t == 1.0


def test_update_expertise_monotonic(spl_config):
    l0 = update_expertise(0, spl_config)
    l5 = update_expertise(5, spl_config)
    l10 = update_expertise(10, spl_config)
    assert l0 <= l5 <= l10

# ---------------------------------------------------------------------------
# SPL_train_step
# ---------------------------------------------------------------------------
def test_spl_train_step_outputs(spl_config, don_model):
    branch_x = jnp.ones((4, 5))
    trunk_x = jnp.ones((4, 3))
    y = jnp.ones((4, 1))
    state = make_state(don_model, branch_x, trunk_x)
    batch = ((branch_x, trunk_x), y)

    result = SPL_train_step(
        state=state,
        apply_fn=don_model.apply,
        batch=batch,
        iteration=0,
        config=spl_config,
    )

    assert len(result) == 5
    new_params, new_state, new_loss_memory, v_batch, lambda_t = result
    assert new_state is not state
    assert not jnp.isinf(new_loss_memory).any()
    assert v_batch.shape == (4,)
    assert lambda_t.shape == ()
