import jax.numpy as jnp
from MFCL.data import generate_data, get_data


def test_generate_data_shapes():
    x, y = generate_data(noise_level=0.1, num_samples=100)
    assert x.shape == (100, 1)
    assert y.shape == (100, 1)


def test_generate_data_noise():
    x, y_low = generate_data(noise_level=0.01, num_samples=500)
    _, y_high = generate_data(noise_level=1.0, num_samples=500)
    var_low = jnp.var(y_low - jnp.sin(2 * jnp.pi * x))
    var_high = jnp.var(y_high - jnp.sin(2 * jnp.pi * x))
    assert var_high > var_low


def test_get_data_synthetic_regression():
    data = get_data(name="synthetic_regression", 
                    noise_level=0.1, 
                    num_samples=50)
    assert "x" in data
    assert "y" in data
    assert data["x"].shape == (50, 1)
    assert data["y"].shape == (50, 1)


def test_generate_data_deterministic():
    x1, y1 = generate_data(noise_level=0.5, num_samples=10)
    x2, y2 = generate_data(noise_level=0.5, num_samples=10)
    assert jnp.allclose(x1, x2)
    assert jnp.allclose(y1, y2)


def test_generate_data_zero_noise():
    x, y = generate_data(noise_level=0.0, num_samples=100)
    expected = jnp.sin(2 * jnp.pi * x)
    assert jnp.allclose(y, expected, atol=1e-6)
