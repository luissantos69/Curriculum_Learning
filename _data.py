from jax import random
import jax.numpy as jnp 
import numpy as np 
import os

def generate_data(noise_level, num_samples=1000):

    np.random.seed(int(42 * noise_level))  # For reproducibility

    x = np.random.uniform(-1, 1, size=(num_samples, 1))
    y = np.sin(2 * np.pi * x) + noise_level * np.random.randn(num_samples, 1)
    return jnp.array(x), jnp.array(y)


def get_data(name, noise_level, num_samples = 1000, test = False, core_data=None):
    
    if name == 'simple_ode':
        return get_data_ODE(noise_level, num_samples, test)
    if name == 'simple_ode_spl':
        return get_data_ODE_spl(noise_level, num_samples, test)
    elif name == 'darcy':
        return get_data_Darcy(noise_level, num_samples, test)
    elif name == 'heat':
        return get_data_Heat(noise_level, num_samples, test, core_data=core_data)
    elif name == 'synthetic_regression':
        x, y = generate_data(noise_level, num_samples)
        return {'x': x, 'y': y}
    else:
        raise ValueError(f"Dataset {name} not recognized.")


def get_data_ODE(level, num_samples = 1000, test = False):
    level_1 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\New_GRF_Euler_lf_0_1_Npts_5.npz'
    level_2 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\New_GRF_Euler_lf_0_1_Npts_10.npz'
    level_3 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\New_GRF_Euler_lf_0_1_Npts_50.npz'
    level_4 = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\New_GRF_Euler_lf_0_1_Npts_100.npz'

    if type(num_samples) is not list:
        num_samples = 4 * [num_samples]
    
    num_samples = num_samples[level - 1]  # Adjusting to the level

    if level == 1:
        lf_data = np.load(os.path.join(level_1))
    elif level == 2:
        lf_data = np.load(os.path.join(level_2))
    elif level == 3:
        lf_data = np.load(os.path.join(level_3))
    elif level == 4:
        lf_data = np.load(os.path.join(level_4))
    else:
        raise ValueError()
    # np.savez(f'New_GRF_Euler_lf_0_1_Npts_100.npz', X_points=X_points, S_samples=S_samples, U_sol=U_sol)
    if test:
        x = lf_data['X_points'].reshape(-1, 1)
        u = lf_data['U_sol'][num_samples:]
        s = lf_data['S_samples'][num_samples:]
    else:
        x = lf_data['X_points'].reshape(-1, 1)
        u = lf_data['U_sol'][:num_samples]
        s = lf_data['S_samples'][:num_samples]

    return (jnp.array(s), jnp.array(x)), jnp.array(u)


def get_test_data(noise_level, num_samples):
    x, y = get_data_ODE(noise_level, num_samples, test=True)
    return {'x': x, 'y': y}


def get_data_ODE_spl(level, num_samples=1000, test=False):
    train_path = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\New_GRF_Euler_lf_0_1_Npts_100_SPL_train.npz'
    test_path = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\New_GRF_Euler_lf_0_1_Npts_100_SPL_test.npz'

    if test:
        lf_data = np.load(os.path.join(test_path))
    else:
        lf_data = np.load(os.path.join(train_path))

    s = lf_data['S_samples'][:num_samples]
    x = lf_data['X_points'].reshape(-1, 1)
    u = lf_data['U_sol'][:num_samples]

    # return {'s': s, 'x': x, 'u': u}
    return ()


def get_data_Darcy(level, num_samples = 1000, test = False):
    k_folder = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\k_fields_3_100_001_005_01.npz'
    u_folder = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\u_solutions_3_100_001_005_01.npz'

    k_data = jnp.load(k_folder, mmap_mode = 'r+', allow_pickle=True)
    u_data = jnp.load(u_folder, mmap_mode = 'r+', allow_pickle=True)

    x = k_data['x']
    

    if type(num_samples) is not list:
        num_samples = 3 * [num_samples]
    
    num_samples = num_samples[level - 1]  # Adjusting to the level

    if level == 3:
        s = k_data['ks_001']
        u = u_data['usol_001']

    elif level == 2:
        s = k_data['ks_005']
        u = u_data['usol_ks_005']

    elif level == 1:
        s = k_data['ks_01']
        u = u_data['usol_01']
    else:
        raise ValueError()

    key = random.PRNGKey(42)
    ids_train = random.choice(key, s.shape[0], 
                              shape=(num_samples,))
    if test:
        x = x.reshape(-1, 1)
        s = s[~ids_train]
        u = u[~ids_train]
    else:
        x = x.reshape(-1, 1)
        s = s[ids_train]
        u = u[ids_train]

    return (jnp.array(s), jnp.array(x)), jnp.array(u)


def get_data_Heat(level, num_samples = 1000, test = False, core_data=None):
    
    if core_data is not None:
        k_data, u_data = core_data
    else:
        k_folder = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\heat_data_share\2D_heat_eq_alpha_Dirichlet.npy'
        u_folder = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\heat_data_share\2D_heat_eq_sol_Dirichlet.npy'
        k_data = jnp.load(k_folder, mmap_mode = 'r+', allow_pickle=True)
        u_data = jnp.load(u_folder, mmap_mode = 'r+', allow_pickle=True)

    
    if type(num_samples) is not list:
        num_samples = 4 * [num_samples]
    
    num_samples = num_samples[level - 1]  # Adjusting to the level

    if level == 1:
        s = k_data.reshape(-1, 1)
        u_data = u_data[:, ::10, ::10, ::10]
        u_data = jnp.moveaxis(u_data, -1, 0)

    elif level == 2:
        s = k_data.reshape(-1, 1)
        u_data = u_data[:, ::5, ::5, ::5]
        u_data = jnp.moveaxis(u_data, -1, 0)

    elif level == 3:
        s = k_data.reshape(-1, 1)
        u_data = u_data[:, ::2, ::2, ::2]
        u_data = jnp.moveaxis(u_data, -1, 0)

    elif level == 4:
        s = k_data.reshape(-1, 1)
        u_data = u_data[:, ::1, ::1, ::1]
        u_data = jnp.moveaxis(u_data, -1, 0)

    else:
        raise ValueError(f"The level {level} does not exist.")

    xxx = jnp.linspace(0, 1, u_data.shape[2])
    yyy = jnp.linspace(0, 1, u_data.shape[3])
    ttt = jnp.linspace(0, 1, u_data.shape[1])
    tt, xx, yy = jnp.meshgrid(ttt, xxx, yyy)
    x = jnp.stack([tt.flatten(), xx.flatten(), yy.flatten()], axis=-1)

    key = random.PRNGKey(42)
    ids_train = random.choice(key, s.shape[0], 
                              shape=(num_samples,))
    
    if test:
        x = x
        s = s[~ids_train].reshape(num_samples, 1)
        u = u_data[~ids_train].reshape(num_samples, -1)
    else:
        x = x
        s = s[ids_train].reshape(num_samples, 1)
        u = u_data[ids_train].reshape(num_samples, -1)

    return (jnp.array(s), jnp.array(x)), jnp.array(u)