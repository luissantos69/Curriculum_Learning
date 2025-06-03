from _curriculum import get_dataset
from _train_step import train_step
import jax
import numpy as np

def train(model, config):
    import flax
    from _train_step import create_train_state
    import jax.numpy as jnp

    key = jax.random.PRNGKey(config['training']['seed'])
    x, _ = get_dataset(0, config)

    state = create_train_state(key, model, config['training']['learning_rate'], x)

    model_fn = jax.jit(model.apply)

    train_steper = jax.jit(train_step, static_argnums=1)
    cl_scheduler = config['training']['curriculum_schedule']
    train_losses, test_losses = [], []

    # TODO: Refactor this to use the correct names 
    # TODO: Improve efficiency (don't recompute the dataset every time)
    x_test, y_test = get_dataset(-1, config)

    for epoch in range(config['training']['num_epochs']):

        curriculum_level = min(epoch // cl_scheduler, 
                               len(config['dataset']['noise_levels']) - 1)
        
        x, y = get_dataset(curriculum_level, config)

        for _ in range(len(x) // config['training']['batch_size']):
            idx = np.random.choice(len(x), config['training']['batch_size'])
            batch = (x[idx], y[idx])
            params, state, loss = train_steper(state, model_fn, batch)

        if epoch % config['log']['log_interval'] == 0:
            test_loss = jnp.mean((model_fn(state.params, x_test) - y_test) ** 2)
            print(f"Epoch {epoch}, Curriculum Level {curriculum_level}, \
Loss: {loss:.4f}, Test {test_loss:.4f} \n")
            train_losses.append(loss); test_losses.append(test_loss)

    return state, {'train': train_losses, 'test': test_losses}

