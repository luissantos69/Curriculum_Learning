import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from MFCL.train_step import loss_fn, train_step
from MFCL.train_step_DoN import loss_fn as loss_fn_don
from MFCL.train_step_DoN import train_step as train_step_don


def test_loss_fn_output():
    def dummy_apply(params, x):
        return x
    params = {}
    batch = (jnp.ones((4, 3)), jnp.ones((4, 1)))
    loss = loss_fn(params, dummy_apply, batch)
    assert loss.shape == ()
    assert loss >= 0


def test_loss_fn_zero():
    def identity_apply(params, x):
        return x
    params = {}
    x = jnp.array([[1.0], [2.0], [3.0]])
    batch = (x, x)
    loss = loss_fn(params, identity_apply, batch)
    assert jnp.isclose(loss, 0.0, atol=1e-7)


def test_train_step_state_updates():
    model = create_dummy_model()
    rng = jax.random.PRNGKey(0)
    x = jnp.ones((4, 2))
    y = jnp.ones((4, 1))
    params = model.init(rng, x)
    tx = optax.adamw(1e-3)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    batch = (x, y)
    new_params, new_state, loss = train_step(state, model.apply, batch)
    assert new_state is not state
    assert loss > 0


def test_train_step_loss_decreases():
    model = create_dummy_model()
    rng = jax.random.PRNGKey(0)
    x = jnp.ones((4, 2))
    y = jnp.ones((4, 1))
    params = model.init(rng, x)
    tx = optax.adamw(1e-2)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    batch = (x, y)
    _, _, loss1 = train_step(state, model.apply, batch)
    for _ in range(50):
        _, state, loss1 = train_step(state, model.apply, batch)
    _, _, loss2 = train_step(state, model.apply, batch)
    assert loss2 < loss1


def test_train_step_don_output():
    model = create_don_model()
    rng = jax.random.PRNGKey(0)
    branch_x = jnp.ones((4, 5))
    trunk_x = jnp.ones((4, 3))
    y = jnp.ones((4, 1))
    variables = model.init(rng, branch_x, trunk_x)
    params = variables.pop("params")
    tx = optax.adamw(1e-3)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    batch = ((branch_x, trunk_x), y)
    new_params, new_state, loss = train_step_don(state, model.apply, batch)
    assert new_state is not state
    assert loss.shape == ()


def test_loss_fn_don_output():
    def dummy_apply(params, x_branch, x_trunk):
        return jnp.ones((x_branch.shape[0], 1))
    params = {}
    x_branch = jnp.ones((4, 5))
    x_trunk = jnp.ones((4, 3))
    y = jnp.ones((4, 1))
    batch = ((x_branch, x_trunk), y)
    loss, pred = loss_fn_don(params, dummy_apply, batch)
    assert loss.shape == ()
    assert pred.shape == (4, 1)
    assert loss >= 0


def create_dummy_model():
    import flax.linen as nn
    class DummyModel(nn.Module):
        @nn.compact
        def __call__(self, x):
            return nn.Dense(1)(x)
    return DummyModel()


def create_don_model():
    import flax.linen as nn
    class DummyDeepONet(nn.Module):
        @nn.compact
        def __call__(self, branch_x, trunk_x):
            b = nn.Dense(4)(branch_x)
            t = nn.Dense(4)(trunk_x)
            return jnp.einsum("ip,np->in", b, t)
    return DummyDeepONet()
