from jax import random
import jax.numpy as jnp 
import numpy as np 
import os
import pathlib

PWD = pathlib.Path(__file__).parent.parent.parent / "data" / "processed"

def generate_data(noise_level:int, num_samples:int=1000) -> tuple:
    """
    Function to generate synthetic regression data.
    
    Args:
        noise_level: Noise level to be added to the data
        num_samples: Number of samples to generate
    
    Returns:
        (x, y): A tuple containing input data x and output data y.
    """
    key = int(42 * noise_level)  # For reproducibility
    key = random.PRNGKey(key)
    
    if type(num_samples) is not list:
        num_samples = 3 * [num_samples]
        
    num_samples = num_samples[noise_level - 1]  # Adjusting to the level

    if noise_level == 1:
        x = random.uniform(key, shape=(num_samples, 1),
                           minval=-1.0, maxval=1.0)
        _noise = 0.1 * random.normal(key, shape=(num_samples, 1))
        y = jnp.sin(2*jnp.pi*x) + _noise
    elif noise_level == 0:
        x = random.uniform(key, shape=(num_samples, 1),
                           minval=-1.0, maxval=1.0)
        _noise = 0.0 * random.normal(key, shape=(num_samples, 1))
        y = jnp.sin(2*jnp.pi*x) + _noise
    elif noise_level == 2:
        x = random.uniform(key, shape=(num_samples, 1),
                           minval=-1.0, maxval=1.0)
        _noise = 0.01 * random.normal(key, shape=(num_samples, 1))
        y = jnp.sin(2*jnp.pi*x) + _noise
    elif noise_level == 3:
        x = random.uniform(key, shape=(num_samples, 1),
                           minval=-1.0, maxval=1.0)
        _noise = 0.001 * random.normal(key, shape=(num_samples, 1))
        y = jnp.sin(2*jnp.pi*x) + _noise
    else:
        raise ValueError()
    
    return x, y


def get_data(name:str, noise_level:int, num_samples:int = 1000, 
             test:bool = False, core_data=None,
             Gt:int = 64) -> tuple:
    """
    General function to load data based on the dataset name.
    
    Args:
        name(str): Name of the dataset or problem.
        noise_level(int): Noise level to be added to the data.
        num_samples(int): Number of samples to generate or load.
        test(bool): Whether to load test data or training data.
        core_data: Core data required for certain datasets.
        Gt(int): Grid size for the data.
    """

    if name == 'simple_ode':
        return get_data_ODE(noise_level, num_samples, test)
    if name == 'simple_ode_spl':
        return get_data_ODE_spl(noise_level, num_samples, test)
    elif name == 'darcy':
        return get_data_Darcy(noise_level, num_samples, test)
    elif name == 'heat':
        return get_data_Heat(noise_level, num_samples, test, 
                             core_data=core_data)
    elif name == 'synthetic_regression':
        x, y = generate_data(noise_level, num_samples)
        return (jnp.array(x), 0.0), jnp.array(y)
    elif name == 'burgers':
        return get_data_burgers(noise_level, num_samples, test, Gt)
    elif name == 'hydraulic_fracture':
        return get_data_hydraulic_fracture(noise_level, num_samples, test, Gt=Gt)
    else:
        raise ValueError(f"Dataset {name} not recognized.")


def get_data_ODE(level:int, 
                 num_samples:int = 1000, 
                 test:bool = False):
    """
    Function to load data for a simple ODE (Antiderivative) problem.
    
    Args:
        level(int): Difficulty level.
        num_samples(int): Number of samples to generate or load.
        test(bool): Whether to load test data or training data.

    Returns:
        ((branch, trunk), outputs): A tuple containing input data (s, x)
            and output data u.
    """
    pwd = str(PWD) + r'\mf_data_ode_new'

    level_1 = fr'{pwd}\New_GRF_Euler_lf_0_1_Npts_5.npz'
    level_2 = fr'{pwd}\New_GRF_Euler_lf_0_1_Npts_10.npz'
    level_3 = fr'{pwd}\New_GRF_Euler_lf_0_1_Npts_50.npz'
    level_4 = fr'{pwd}\New_GRF_Euler_lf_0_1_Npts_100.npz'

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


def get_test_data(noise_level:int, 
                  num_samples:int):
    """
    Function to get test data for simple ODE problem.
    
    Args:
        noise_level(int): Noise level to be readed to the data.
        num_samples(int): Number of samples to generate or load.
    """
    x, y = get_data_ODE(noise_level, num_samples, test=True)
    return {'x': x, 'y': y}


def get_data_ODE_spl(level:int, 
                     num_samples:int = 1000, 
                     test:bool = False):
    """
    Docstring for get_data_ODE_spl
    
    Args:
        level(int): Difficulty level
        num_samples(int): Number of samples to generate or load.
        test(bool): Whether to load test data or training data.
    
    Returns:
        tuple: Not defined yet.
    """
    # TODO -> Implement it correctly! 
    pwd = str(PWD) + r'\mf_data_ode_new'
    train_path = fr'{pwd}\New_GRF_Euler_lf_0_1_Npts_100_SPL_train.npz'
    test_path = fr'{pwd}\New_GRF_Euler_lf_0_1_Npts_100_SPL_test.npz'

    if test:
        lf_data = np.load(os.path.join(test_path))
    else:
        lf_data = np.load(os.path.join(train_path))

    s = lf_data['S_samples'][:num_samples]
    x = lf_data['X_points'].reshape(-1, 1)
    u = lf_data['U_sol'][:num_samples]

    # return {'s': s, 'x': x, 'u': u}
    return ()


def get_data_Darcy(level:int, 
                   num_samples:int = 1000, 
                   test:bool = False):
    """
    Function to load data for 2D Darcy Flow problem.
    
    Args:
        level(int): Difficulty level
        num_samples(int): Number of samples to generate or load.
        test(bool): Whether to load test data or training data.
    
    Returns:
        ((s, y), P): A tuple containing input data (s, x) and 
        output pressure data P.
    """
    # TODO: Define this function properly later to inform the outputs.
    pwd = str(PWD) + r'\data_darcy_ss_tx'
    k_folder = fr'{pwd}\k_fields_3_100_001_005_01.npz'
    u_folder = fr'{pwd}\u_solutions_3_100_001_005_01.npz'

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


def get_data_Heat(level:int, 
                  num_samples:int = 1000, 
                  test:bool = False, 
                  core_data=None):
    
    """
    Function to load data for 2D space and time Heat Equation problem.
    
    Args: 
        level(int): level of difficulty to be loaded.
        num_samples(int): Number of samples to be loaded.
        test(bool): Whether to load test data or training data.
        core_data: Core data if already loaded.
    
    Returns:
        ((s, x), u): A tuple containing input data (s, x) and 
        output data T(x).
    """
    if core_data is not None:
        k_data, u_data = core_data
    else:
        pwd = str(PWD) + r'\heat_MF_data'
        k_folder = fr'{pwd}\2D_heat_eq_alpha_Dirichlet.npy'
        u_folder = fr'{pwd}\2D_heat_eq_sol_Dirichlet.npy'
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


def get_data_burgers(level:int, 
                     num_samples:int = 1000, 
                     test:bool = False, 
                     Gt:int = 64):

    """"
    Function to load data for 1D space and time Burgers problem.

    Ps) This function has a new dynamic, it takes the data related to
    the level passed and does a manual downscaling for the working grid 
    defined by Gt.
    
    Args:
        level(int): level of difficulty to be loaded.
        num_samples(int): Number of samples to be loaded.
        test(bool): Whether to load test data or training data.
        Gt(int): Grid of trabalho (working grid).

    Returns:
        ((s, x), u): A tuple containing input data (s, x) and
        output data u(x).
    """
    from jax import random  

    v_level = {1: 16, 2: 32, 3: 64, 4: 128, 5: 256, 6: 512, 7: 1024}
    level_grid = v_level.get(level, level)
    assert Gt <= level_grid, \
        f"Gt must be <= to the level. Got Gt={Gt} > level={v_level.get(level, level)}."
    
    workGrid = Gt

    pwd_folder = str(PWD) + r'\burgers_MF_data'
    inp_path = r'burgers_initial_conditions.npz'

    lv16  = r'burgers_solutions_nx16.npz'
    lv32  = r'burgers_solutions_nx32.npz'
    lv64  = r'burgers_solutions_nx64.npz'
    lv128 = r'burgers_solutions_nx128.npz'
    lv256 = r'burgers_solutions_nx256.npz'
    lv512 = r'burgers_solutions_nx512.npz'
    lv1024 = r'burgers_solutions_nx1024.npz'


    if type(num_samples) is not list:
        num_samples = 7 * [num_samples]


    load_inputs = jnp.load(os.path.join(pwd_folder, inp_path), 
                           mmap_mode='r', allow_pickle=True)

    if level == 1 or level == 16:
        num_samples = num_samples[0]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv16), 
                     mmap_mode='r', allow_pickle=True)
    elif level == 2 or level == 32:
        num_samples = num_samples[1]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv32), 
                     mmap_mode='r', allow_pickle=True)
    elif level == 3 or level == 64:
        num_samples = num_samples[2]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv64), 
                     mmap_mode='r', allow_pickle=True)
    elif level == 4 or level == 128:
        num_samples = num_samples[3]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv128), 
                     mmap_mode='r', allow_pickle=True)
    elif level == 5 or level == 256:
        num_samples = num_samples[4]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv256), 
                     mmap_mode='r', allow_pickle=True)
    elif level == 6 or level == 512:
        num_samples = num_samples[5]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv512), 
                     mmap_mode='r', allow_pickle=True)
    elif level == 7 or level == 1024:
        num_samples = num_samples[6]  # Adjusting to the level
        s = jnp.load(os.path.join(pwd_folder, lv1024), 
                     mmap_mode='r', allow_pickle=True)
    else:
        raise ValueError(f"The level {level} does not exist.")

    
    # Additional information: 
    timeSteps = 10
    factor = s['u_vals'].shape[-1] // workGrid

    xxx = jnp.arange(0, 2*jnp.pi, 2*jnp.pi/workGrid)
    ttt = jnp.linspace(0, 100., timeSteps)
    tt, xx = jnp.meshgrid(ttt, xxx, indexing='ij')

    x = jnp.stack([tt.flatten(), xx.flatten()], axis=-1)

    key = random.PRNGKey(42)
    ids_train = random.choice(key, 
                              s['u_vals'].shape[0], 
                              shape=(num_samples,))
    
    
    if test:
        xt = x
        xb = load_inputs['u0'][~ids_train, ::1024//workGrid]
        u  = s['u_vals'][~ids_train, ::11, ::factor].reshape(num_samples, -1)
    else:
        xt = x
        xb = load_inputs['u0'][ids_train, ::1024//workGrid]
        u  = s['u_vals'][ids_train, ::11, ::factor].reshape(num_samples, -1)

    return (jnp.array(xb), jnp.array(xt)), jnp.array(u)


def get_data_hydraulic_fracture(level:int, 
                     num_samples:int = 200, 
                     test:bool = False, 
                     threshold:float = 10.0,
                     Gt:int = 64):

    """"
    Function to load data for 1D space and time Burgers problem.

    Ps) This function has a new dynamic, it takes the data related to
    the level passed and does a manual downscaling for the working grid 
    defined by Gt.
    
    Args:
        level(int): level of difficulty to be loaded.
        num_samples(int): Number of samples to be loaded.
        test(bool): Whether to load test data or training data.
        Gt(int): Grid of trabalho (working grid).

    Returns:
        ((s, x), u): A tuple containing input data (s, x) and
        output data u(x).
    """
    from jax import random  

    # v_level = {1: 16, 2: 32}
    # level_grid = v_level.get(level, level)
    # assert Gt <= level_grid, \
    #     f"Gt must be <= to the level. Got Gt={Gt} > level={v_level.get(level, level)}."
    # workGrid = Gt
    assert threshold < 100, "Threshold must be positive."
    pwd_folder = str(PWD) + r'\hydraulic_fracture'

    if type(num_samples) is not list:
        num_samples = 2 * [num_samples]

    if level == 2 or level == 16:
        k_path      = r'PERM_150.npy' 
        f_path      = r'FLOW_150.npy' 
        coords_path = r'coords_HF.npy'
        out_path    = r'PFOPEN_HF_150.npy'
        nSamples    = 150 
        assert num_samples[1] <= nSamples, \
            f"num_samples[0] must be <= to the number of samples in the dataset. Got num_samples[0]={num_samples[0]} > nSamples={nSamples}."
        samples2remove = [0,]

        k_data = np.load(os.path.join(pwd_folder, k_path))
        k_data = np.delete(k_data, samples2remove, axis=0)
        f_data = np.load(os.path.join(pwd_folder, f_path))
        f_data = np.delete(f_data, samples2remove, axis=0)
        coords_data = np.load(os.path.join(pwd_folder, coords_path))
        out_data = np.load(os.path.join(pwd_folder, out_path))
        out_data = np.delete(out_data, samples2remove, axis=0)
        num_samples = num_samples[1]

        
    elif level == 1 or level == 32:
        k_path      = r'PERM_296.npy' 
        f_path      = r'FLOW_296.npy' 
        coords_path = r'coords_HF.npy'
        out_path    = r'PFOPEN_LF_296.npy'
        out_path    = r'PFOPEN_LF_296_interp_HF.npy'
        nSamples    = 296 
        assert num_samples[0] <= nSamples, \
            f"num_samples[0] must be <= to the number of samples in the dataset. Got num_samples[0]={num_samples[0]} > nSamples={nSamples}."
        samples2remove = [0, 51, 101, 150]
        k_data = np.load(os.path.join(pwd_folder, k_path))
        k_data = np.delete(k_data, samples2remove, axis=0)
        f_data = np.load(os.path.join(pwd_folder, f_path))
        f_data = np.delete(f_data, samples2remove, axis=0)
        coords_data = np.load(os.path.join(pwd_folder, coords_path))
        out_data = np.load(os.path.join(pwd_folder, out_path))
        out_data = np.delete(out_data, samples2remove, axis=0)
        num_samples = num_samples[0]


    else:
        raise ValueError(f"The level {level} does not exist.")

    # Apply threshold to the output data
    if threshold != None: 
        select_index = np.where(coords_data[:, 0] <= threshold)[0]
        coords_data = coords_data[select_index]
        out_data = out_data[:, select_index]

    # Ajuste para usar só o last step: 
    out_data = out_data[..., -1]
    
    key = random.PRNGKey(42)
    ids_train = random.choice(key, 
                              a = np.arange(nSamples,), 
                              shape = (num_samples, 1))
    
    if test:
        xt = coords_data
        xt[:, 0] = xt[:, 0] / threshold  # Normalize the first column
        xt[:, 1] = (xt[:, 1] - xt[:, 1].min()) / (xt[:, 1].max() - xt[:, 1].min())        # Normalize the second column
        xb1 = k_data[~ids_train].squeeze(axis=1)
        xb2 = f_data[~ids_train].squeeze(axis=1)
        xb  = np.concatenate([xb1, xb2], axis=-1)
        u  = out_data[~ids_train].reshape(num_samples, -1)
    else:
        xt = coords_data
        xt[:, 0] = xt[:, 0] / threshold  # Normalize the first column
        xt[:, 1] = (xt[:, 1] - xt[:, 1].min()) / (xt[:, 1].max() - xt[:, 1].min())        # Normalize the second column
        xb1 = k_data[ids_train].squeeze(axis=1)
        xb2 = f_data[ids_train].squeeze(axis=1)
        xb  = np.concatenate([xb1, xb2], axis=-1)
        u  = out_data[ids_train].reshape(num_samples, -1)


    return (jnp.array(xb), jnp.array(xt)), jnp.array(u)