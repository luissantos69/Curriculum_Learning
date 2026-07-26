import jax
import jax.numpy as jnp
from MFCL.model import MLP, DeepONet_MLP


def test_mlp_init():
    model = MLP(layers=[16, 8], output_dim=1)
    key = jax.random.PRNGKey(0)
    x = jnp.ones((4, 5))
    params = model.init(key, x)
    assert params is not None


def test_mlp_forward_shape():
    model = MLP(layers=[16, 8], output_dim=1)
    key = jax.random.PRNGKey(0)
    x = jnp.ones((4, 5))
    params = model.init(key, x)
    out = model.apply(params, x)
    assert out.shape == (4, 1)


def test_mlp_with_custom_activation():
    model = MLP(layers=[8], output_dim=2, activation=jax.nn.relu)
    key = jax.random.PRNGKey(0)
    x = jnp.ones((3, 4))
    params = model.init(key, x)
    out = model.apply(params, x)
    assert out.shape == (3, 2)


def test_deeponet_init():
    model = DeepONet_MLP(branch_layers=[8, 8], trunk_layers=[8, 8])
    key = jax.random.PRNGKey(0)
    branch_x = jnp.ones((4, 10))
    trunk_x = jnp.ones((4, 3))
    params = model.init(key, branch_x, trunk_x)
    assert params is not None


def test_deeponet_forward_shape():
    model = DeepONet_MLP(branch_layers=[8, 8], trunk_layers=[8, 8])
    key = jax.random.PRNGKey(0)
    branch_x = jnp.ones((4, 10))
    trunk_x = jnp.ones((6, 3))
    params = model.init(key, branch_x, trunk_x)
    out = model.apply(params, branch_x, trunk_x)
    assert out.shape == (4, 6)


def test_deeponet_single_layer():
    model = DeepONet_MLP(branch_layers=[4], trunk_layers=[4])
    key = jax.random.PRNGKey(0)
    branch_x = jnp.ones((2, 5))
    trunk_x = jnp.ones((3, 2))
    params = model.init(key, branch_x, trunk_x)
    out = model.apply(params, branch_x, trunk_x)
    assert out.shape == (2, 3)
