from _curriculum import Curriculum
from _train_step import train_step
import jax
import numpy as np

def train(model, config):
    import flax
    from _train_step import create_train_state
    import jax.numpy as jnp

    CL = Curriculum(config)

    key = jax.random.PRNGKey(config['training']['seed'])
    x = CL.TS.DM.get_difficulty_OS(config['dataset']['noise_levels'][0])['x']

    state = create_train_state(key, model, config['training']['learning_rate'], x)

    model_fn = jax.jit(model.apply)

    train_steper = jax.jit(train_step, static_argnums=1)

    # cl_scheduler = config['curriculum']['curriculum_schedule']
    train_losses, test_losses = [], []

    # TODO: Refactor this to use the correct names 
    # TODO: Improve efficiency (don't recompute the dataset every time)

    test_data = CL.TS.DM.get_difficulty_OS(config['dataset']['noise_levels'][1])
    x_test, y_test = test_data['x'], test_data['y']
    
    for epoch in range(config['training']['num_epochs']):

        # Update the curriculum level (model's expertise) based on the epoch
        CL.update_rule(epoch)

        # Get the dataset for the current expertise level
        train_data = CL.TS.get_data_for_expertize()
        x, y = train_data['x'], train_data['y']

        # for _ in range(len(x) // config['training']['batch_size']):
        key_train = jax.random.PRNGKey(config['training']['seed'] + epoch)
        idx = jax.random.choice(key_train, len(x), (config['training']['batch_size'],))
        batch = (x[idx], y[idx])
        _, state, loss = train_steper(state, model_fn, batch)

        if epoch % config['log']['log_interval'] == 0:
            test_loss = jnp.mean((model_fn(state.params, x_test) - y_test) ** 2)
            print_loss(epoch, CL.TS.expertize, loss, test_loss)
            train_losses.append(loss); test_losses.append(test_loss)

    return state, {'train': train_losses, 'test': test_losses}


def print_loss(epoch, CL, loss, test_loss):
    print(f"Epoch {epoch}, Curriculum Level {CL}, Loss: {loss:.4f}, Test {test_loss:.4f} \n")
