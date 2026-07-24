from functools import partial
from time import time
from .curriculum import Curriculum, TrainingSchedule, DifficultyMeasurer
import jax
import numpy as np
from .data import get_data

def train(model, config):
    """
    Method for implementing the main training loop with 
    curriculum learning.
    
    Args:
        model(Flax Module): The model to be trained.
        config(dict): Configuration dictionary containing 
            training parameters.
    
    Returns:
        state: Current model state after few training 
        iterations.
        logs: Training logs and/or metrics.
    """

    import flax
    import jax.numpy as jnp

    if config['dataset']['type'] == 'synthetic_regression': 
        from .train_step import create_train_state
        if config['curriculum']['ts_type'] == 'SPL':
            from .train_step_SPL import SPL_train_step_DON as train_step
        else:
            from .train_step import train_step
        
    elif config['dataset']['type'] in ['simple_ode', 'darcy', 'heat', 'burgers']:
        from .train_step_DoN import create_train_state
        if config['curriculum']['ts_type'] == 'SPL':
            from .train_step_SPL import SPL_train_step_DON as train_step
        else:
            from .train_step_DoN import train_step

    else:
        raise ValueError(f"Problem {config['dataset']['type']} is not supported.") 

    print('Initializing Curriculum Learning object...')
    difficulty_measurer = DifficultyMeasurer(config)
    training_scheduler = TrainingSchedule(config, 
                                          difficulty_measurer=difficulty_measurer)
    CL = Curriculum(config, 
                    training_scheduler=training_scheduler,
                    difficulty_measurer=difficulty_measurer)

    print('Initializing training state...')
    key = jax.random.PRNGKey(config['training']['seed'])

    #########################################
    # Create state based on the problem type:
    #########################################
    if config['dataset']['type'] == 'synthetic_regression': 
        x = CL.TS.DM.get_difficulty_OS(config['dataset']['noise_levels'][0])['x']
        state = create_train_state(key, model, config['training']['learning_rate'], x)
    
    elif config['dataset']['type'] == 'simple_ode':
        branch_dummy = jnp.empty(shape = (1, 100)) # (bs, sensors)
        trunk_dummy = np.ones(shape = (1, 1)) # (bs, d)
        if config['training']['state'] is None:
            state = create_train_state(key,
                                    branch_dummy, 
                                    trunk_dummy,
                                    config['training']['learning_rate'],
                                    model)
        else: 
            state = config['training']['state']

    elif config['dataset']['type'] == 'darcy':
        branch_dummy = jnp.empty(shape = (1, 512)) # (bs,
        trunk_dummy = np.ones(shape = (1, 1))
        if config['training']['state'] is None:
            state = create_train_state(key,
                                    branch_dummy, 
                                    trunk_dummy,
                                    config['training']['learning_rate'],
                                    model)
        else: 
            state = config['training']['state']
    
    elif config['dataset']['type'] == 'heat':
        branch_dummy = jnp.empty(shape = (1, 1)) # (bs, m)
        trunk_dummy = np.ones(shape = (1, 3))
        if config['training']['state'] is None:
            state = create_train_state(key,
                                    branch_dummy, 
                                    trunk_dummy,
                                    config['training']['learning_rate'],
                                    model)
        else: 
            state = config['training']['state']
    
    elif config['dataset']['type'] == 'burgers':
        branch_dummy = jnp.empty(shape = (1, 64)) # (bs, m)
        trunk_dummy = np.ones(shape = (1, 2))
        if config['training']['state'] is None:
            state = create_train_state(key,
                                    branch_dummy, 
                                    trunk_dummy,
                                    config['training']['learning_rate'],
                                    model)
        else: 
            state = config['training']['state']

    model_fn = jax.jit(model.apply)

    if config['curriculum']['ts_type'] == 'SPL':
        # If SPL, we need to pass the config to the train step
        train_step = partial(train_step, config=config)
        
    train_steper = jax.jit(train_step,
                           static_argnames=("apply_fn",)
                           )
    
    # Data savers in case of SPL:
    train_losses, test_losses = [], []
    if config['curriculum']['ts_type'] == 'SPL':
        # TODO -> I'm not using this now, but I'll need it later
        TRAINING_IDS = []
        Gloss, Lloss = [], []
        preds_loc = []
        

    n_s = config['dataset']['num_samples']
    num_samples_ = n_s if type(n_s) is int else n_s[-1]
    test_data = get_data(name=config['dataset']['type'], 
                         noise_level=config['dataset']['noise_levels'][-1], 
                         num_samples=num_samples_, 
                         test=True
                        )
    (s, x), u = test_data
    x_test, y_test = ((s, x), u)

    if config['curriculum']['ts_type'] == 'SPL':
        train_data = get_data(name=config['dataset']['type'], 
                            noise_level=config['dataset']['noise_levels'][0], 
                            num_samples=config['dataset']['num_samples'], 
                            test=False
                            )
        (x_train, xt_train), y_train = train_data

    N = n_s if type(n_s) is int else sum(n_s)
    loss_memory = jnp.full((N,), jnp.inf)
    v_memory = jnp.zeros((N,))
    V_MEM = []
    LOSS_MEM = []
    for epoch in range(config['training']['num_epochs']):

        # Update the curriculum level (model's expertise) based on the epoch
        CL.update_rule(epoch)

        # Get the dataset for the current expertise level
        #TODO adjust this for just if epoch == 0
        if config['curriculum']['ts_type'] == 'SPL':
            X, y = ((x_train, xt_train), y_train)
        else:
            train_data = CL.get_data_for_expertize()
            X = (train_data['x'], train_data.get('xt', None))
            y = train_data['y']

        if config['curriculum']['is_don']:
            x_branch, x_trunk = X

        bs = min(config['training']['batch_size'], x_branch.shape[0])

        key_train = jax.random.PRNGKey(config['training']['seed'] + epoch)

        #######
        if config['curriculum']['dm_type'] == 'baby_step':
            expertise__ = CL.TS.expertize
            # round expertise to upper level
            expertise__ = jnp.ceil(expertise__)


            p_i = [config['dataset']['num_samples'][config['dataset']['noise_levels'][i]-1] for i in range(expertise__+1)]
            N = sum(p_i)
            p = jnp.concatenate(
                [jnp.ones(p_i[i]) / N for i in range(len(p_i))]
            )

            # Para fazer proporcional ao do nível de dificuldade (chame mais do dificil)
            # nLevels = [config['dataset']['noise_levels'][i] for i in range(expertise__+1)]
            # p = jnp.concatenate([jnp.ones(p_i[i]) * nLevels[i] / N for i in range(len(p_i))])
            
            idx = jax.random.choice(key_train, len(x_branch), 
                                    (bs,),
                                    replace=False,
                                    p=p
                                    )
        else:
        #######
            idx = jax.random.choice(key_train, len(x_branch), 
                                    (bs,),
                                    replace=False
                                    )
            
        if config['curriculum']['is_don']:
            batch = ((x_branch[idx], x_trunk), y[idx])

        if config['dataset']['type'] == 'synthetic_regression':
            batch = (X[idx], y[idx])
        
        
        tic = time()
        if config['curriculum']['ts_type'] == 'SPL': 
            # Just in case:
            # params, state, loss, local_loss, lambda_t, v_star, ids, preds_local = \
            _, state, loss_memory, loss, lambda_t, v_batch, _, _ = \
                train_steper(state=state,
                             apply_fn=model_fn,
                             batch=batch,
                             iteration=epoch,
                             batch_idx=idx,
                             loss_memory=loss_memory)
        else:
            _, state, loss = train_steper(state, model_fn, batch)

        tac_ = time()
        tac = tac_ - tic
        if epoch % config['log']['log_interval'] == 0:
            print(f'time per epoch: {tac:.4f} seconds')
            if config['curriculum']['is_don']:
                test_pred = model_fn({'params': state.params}, 
                                     x_test[0], x_test[1])
            else:
                test_pred = model_fn(state.params, x_test)
            
            test_loss = jnp.mean((test_pred - y_test) ** 2)
            # print_loss(epoch, CL.TS.expertize, loss, test_loss)

            if config['curriculum']['ts_type'] == 'SPL':
                # TODO -> remove after verification!
                v_memory = v_memory.at[idx].set(v_batch)
                loss_global_no_inf = loss_memory[~jnp.isinf(loss_memory)]
                print_loss(epoch, lambda_t, jnp.mean(loss_global_no_inf**2), test_loss)
                LOSS_MEM.append(loss_memory) 
                V_MEM.append(v_memory)
                train_losses.append(loss_memory); test_losses.append(test_loss)
            else:
                print_loss(epoch, CL.TS.expertize, loss, test_loss)
                train_losses.append(loss); test_losses.append(test_loss)


    return state, {'train': train_losses, 'test': test_losses, 'v_memory': V_MEM, 'loss_memory': LOSS_MEM, 'config': config}


def print_loss(epoch, CL, loss, test_loss):
    print(f"Epoch {epoch}, Curriculum Level {CL:2e}, Loss: {loss:.4e}, Test {test_loss:.4e} \n")
