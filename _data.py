import jax.numpy as jnp 
import numpy as np 

def generate_data(noise_level, num_samples=1000):
    x = np.random.uniform(-1, 1, size=(num_samples, 1))
    y = np.sin(2 * np.pi * x) + noise_level * np.random.randn(num_samples, 1)
    return jnp.array(x), jnp.array(y)
