import jax.numpy as jnp 
import numpy as np 
import os

def generate_data(noise_level, num_samples=1000):

    np.random.seed(int(42 * noise_level))  # For reproducibility

    x = np.random.uniform(-1, 1, size=(num_samples, 1))
    y = np.sin(2 * np.pi * x) + noise_level * np.random.randn(num_samples, 1)
    return jnp.array(x), jnp.array(y)


def get_data_ODE(level, num_samples = 1000):
    level_1 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\mf_data\GRF_Euler_lf_0_1_h_0_1.npz'
    level_2 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\mf_data\GRF_Euler_lf_0_05_h_0_1.npz'
    level_3 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\mf_data\GRF_Euler_lf_0_01_h_0_1.npz'

    if level == 1:
        lf_data = np.load(os.path.join(level_1))
    elif level == 2:
        lf_data = np.load(os.path.join(level_2))
    elif level == 3:
        lf_data = np.load(os.path.join(level_3))
    else:
        raise ValueError()

    x = lf_data['X_train'][0].reshape(-1,1)
    u = lf_data['U_train'][:num_samples]
    s = lf_data['S_train'][:num_samples]

    return (jnp.array(s), jnp.array(x)), jnp.array(u)