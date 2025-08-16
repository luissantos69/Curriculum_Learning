from _curriculum import Curriculum
import jax
import numpy as np

def train(model, config):
    import flax
    import jax.numpy as jnp

    if config['dataset']['type'] == 'synthetic_regression': 

        from _train_step import create_train_state
        if config['curriculum']['dm_type'] == 'SPL':
            from _train_step_SPL import SPL_train_step_DON as train_step
        else:
            from _train_step import train_step
        
    elif config['dataset']['type'] == 'simple_ode':

        from _train_step_DoN import create_train_state
        if config['curriculum']['dm_type'] == 'SPL':
            from _train_step_SPL import SPL_train_step_DON as train_step
        else:
            from _train_step_DoN import train_step

    else:
        raise ValueError(f"Problem {config['dataset']['type']} defined wrong.") 

    CL = Curriculum(config)

    key = jax.random.PRNGKey(config['training']['seed'])
    if config['dataset']['type'] == 'synthetic_regression': 
        x = CL.TS.DM.get_difficulty_OS(config['dataset']['noise_levels'][0])['x']
        state = create_train_state(key, model, config['training']['learning_rate'], x)
    
    elif config['dataset']['type'] == 'simple_ode':
        branch_dummy = jnp.empty(shape = (1, 100)) # (bs, sensors)
        trunk_dummy = np.ones(shape = (1, 1)) # (bs, d)
        dummy = (branch_dummy, trunk_dummy)
        state = create_train_state(key,
                                   branch_dummy, 
                                   trunk_dummy,
                                   config['training']['learning_rate'],
                                   model)


    model_fn = jax.jit(model.apply)

    train_steper = jax.jit(train_step, static_argnums=1)

    # cl_scheduler = config['curriculum']['curriculum_schedule']
    train_losses, test_losses = [], []

    # Data savers in case of SPL:
    if config['curriculum']['dm_type'] == 'SPL':
        TRAINING_IDS = []
        Gloss, Lloss = [], []
        preds_loc = []

    # TODO: Refactor this to use the correct names 
    # TODO: Improve efficiency (don't recompute the dataset every time)

    test_data = CL.TS.DM.get_difficulty_OS(config['dataset']['noise_levels'][-1])
    x_test, y_test = test_data['x'], test_data['y']
    
    for epoch in range(config['training']['num_epochs']):

        # Update the curriculum level (model's expertise) based on the epoch
        CL.update_rule(epoch)

        # Get the dataset for the current expertise level
        train_data = CL.TS.get_data_for_expertize()
        X, y = train_data['x'], train_data['y']

        if config['dataset']['type'] == 'simple_ode':
            x, xt = X

        key_train = jax.random.PRNGKey(config['training']['seed'] + epoch)
        idx = jax.random.choice(key_train, len(x), (config['training']['batch_size'],))
        
        if config['dataset']['type'] == 'simple_ode':
            batch = ((x[idx], xt), y[idx])
            
        if config['curriculum']['dm_type'] == 'SPL': 
            # params, state, loss, local_loss, lambda_t, v_star, ids, preds_local = \
            _, state, loss, _, lambda_t, _, _, _ = \
                train_steper(state=state,
                             apply_fn=model_fn,
                             batch=batch,
                             iteraction=epoch)
        else:
            _, state, loss = train_steper(state, model_fn, batch)

        if epoch % config['log']['log_interval'] == 0:
            # TODO  -> Verificar se isso está correto, pois acredito que
            # não deveria funcionar para MLP case!
            test_pred = model_fn({'params': state.params}, x_test[0], x_test[1])
            test_loss = jnp.mean((test_pred - y_test) ** 2)
            print_loss(epoch, CL.TS.expertize, loss, test_loss)

            if config['curriculum']['dm_type'] == 'SPL':
                # TODO -> remove after verification!
                print_loss(epoch, lambda_t, loss, test_loss)
                print_loss(epoch, CL.TS.expertize, loss, test_loss)

            train_losses.append(loss); test_losses.append(test_loss)

    return state, {'train': train_losses, 'test': test_losses}


def print_loss(epoch, CL, loss, test_loss):
    print(f"Epoch {epoch}, Curriculum Level {CL}, Loss: {loss:.4f}, Test {test_loss:.4f} \n")
