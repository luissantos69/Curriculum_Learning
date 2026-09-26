import logging
from functools import partial
from time import time
from typing import Any
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
import optax
from .curriculum import Curriculum, TrainingSchedule, DifficultyMeasurer
from .data import create_dataset
from .config import Config
from .trainStep import train_step, SPL_train_step

logging.basicConfig(level=logging.INFO, 
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


SHAPES = {
    "simple_ode":       {"branch": (1, 100), "trunk": (1, 1)},
    "darcy":            {"branch": (1, 512), "trunk": (1, 1)},
    "heat":             {"branch": (1, 1),   "trunk": (1, 3)},
    "burgers":          {"branch": (1, 64),  "trunk": (1, 2)},
    "synthetic_regression": {"layers": (1, 1)},
    "hydraulic_fracture": {"branch_1": (1, 10), "branch_2": (1, 1), "trunk": (1, 2)}
}


class StateInitializer:
    def __init__(self, config: Config, model: Any):
        self.config = config
        self.model = model
        self.optimizer = optax.adamw(learning_rate=self.config.training.learning_rate)
        self.trainKey = jax.random.PRNGKey(self.config.training.seed)

    def create(self) -> TrainState:
        if self.config.curriculum.is_don is False:
            return self._init_mlp()
        if self.config.curriculum.is_mionet:
            return self._init_mionet()
        return self._init_deeponet()

    def _init_mlp(self):
        shape = SHAPES[self.config.dataset.type]
        dummy = jnp.empty(shape["layers"])
        init_rng, _ = jax.random.split(self.trainKey)
        variables = self.model.init({"params": init_rng}, dummy)
        params = variables.pop("params")
        state = TrainState.create(apply_fn=self.model.apply,
                                  params=params,
                                  tx=self.optimizer)
        return state

    def _init_deeponet(self):
        shape = SHAPES[self.config.dataset.type]
        branch_dummy = jnp.empty(shape["branch"])
        trunk_dummy = jnp.ones(shape["trunk"])
        init_rng, _ = jax.random.split(self.trainKey)
        variables = self.model.init({"params": init_rng}, 
                                    branch_dummy, trunk_dummy)
        params = variables.pop("params")
        state = TrainState.create(apply_fn=self.model.apply,
                                  params=params,
                                  tx=self.optimizer)
        return state

    def _init_mionet(self):
        shape = SHAPES[self.config.dataset.type]
        branch_dummy2 = jnp.ones(shape["branch_2"])
        branch_dummy1 = jnp.ones(shape["branch_1"])
        branch_dummies = jnp.concatenate([branch_dummy1, branch_dummy2], axis=-1)
        trunk_dummy = jnp.ones(shape["trunk"])
        init_rng, _ = jax.random.split(self.trainKey)
        variables = self.model.init({"params": init_rng}, 
                                    branch_dummies, trunk_dummy)
        params = variables.pop("params")
        state = TrainState.create(apply_fn=self.model.apply,
                                  params=params,
                                  tx=self.optimizer)
        return state


class BatchSampler:
    def __init__(self, config: Config):
        self.config = config
        # Single source of truth for the per-level sample counts: the same
        # alignment (`int` broadcast, sequence length check) done by
        # `DifficultyMeasurer` when it loads the concatenated levels.
        self.num_samples = create_dataset(config).num_samples

    def sample(self, key, x_branch, curriculum):
        if self.config.curriculum.dm_type == "baby_step":
            return self._baby_step(key, x_branch, curriculum)
        return self._random(key, x_branch)

    def _random(self, key, x_branch):
        bs = min(self.config.training.batch_size, x_branch.shape[0])
        idx = jax.random.choice(key, x_branch.shape[0], (bs,), replace=False)
        return idx

    def _baby_step(self, key, x_branch, curriculum):
        expertise = int(jnp.ceil(curriculum.TS.expertize))
        batchSize = min(self.config.training.batch_size, x_branch.shape[0])
        num_samples = self.num_samples
        numberOfLevels = len(num_samples)
        totalSamplesCounts = [sum(num_samples[:i+1]) for i in range(numberOfLevels)]
        
        for e in range(0, expertise+1):
            w_e = jnp.full(num_samples[e], 1.0 / totalSamplesCounts[e])
            if e == 0:
                weights = jnp.full(num_samples[0], 1.0 / totalSamplesCounts[0])
            else:
                weights = jnp.concatenate([weights, w_e])

        probabilities = weights / jnp.sum(weights)
        batchIds = jax.random.choice(key,
                                     totalSamplesCounts[expertise],
                                     shape=(batchSize,),
                                     replace=False, 
                                     p=probabilities)
        return batchIds


class MetricsLogger:
    def __init__(self, config: Config):
        self.log_interval = config.log.log_interval
        self.train_losses = []
        self.test_losses = []
        self.weights = []
        self.expertise = []

    def should_log(self, epoch):
        return epoch % self.log_interval == 0

    def log_spl(self, epoch, lambda_t, loss, test_loss, v_star):
        avg_selected = jnp.mean(v_star) if v_star.shape[0] > 0 else 0.0
        self._print_spl(epoch, lambda_t, loss, test_loss, avg_selected)
        self.train_losses.append(loss)
        self.test_losses.append(test_loss)
        self.weights.append(v_star)
        self.expertise.append(lambda_t)

    def log_predefined(self, epoch, expertise, loss, test_loss):
        self._print(epoch, expertise, loss, test_loss)
        self.train_losses.append(loss)
        self.test_losses.append(test_loss)
        self.expertise.append(expertise)

    def _print(self, epoch, level, loss, test_loss):
        logger.info("Iteration: %d, Expertise: %.1f, Train: %.2e, Test: %.2e", epoch, level, loss, test_loss)

    def _print_spl(self, epoch, level, loss, test_loss, avg_selected):
        logger.info("Iteration: %d, Lambda: %.4f, Train: %.2e, Test: %.2e, Selected: %.1f%%", 
                    epoch, level, loss, test_loss, avg_selected * 100)


def _build_curriculum(config: Config) -> Curriculum:
    dm = DifficultyMeasurer(config)
    ts = TrainingSchedule(config, difficulty_measurer=dm)
    cl = Curriculum(config, training_scheduler=ts, difficulty_measurer=dm)
    return cl


def _build_batch(config:Config, 
                 curriculum: Curriculum, 
                 epoch: int) -> tuple:
    """
    Build a batch of data based on the current curriculum and epoch.

    Args:
        config (Config): The configuration object.
        curriculum (Curriculum): The curriculum object.
        epoch (int): The current epoch number.
    Returns:
        tuple: A tuple containing the input data and labels for the batch.
    """
    if config.curriculum.ts_type == "SPL":        
        return _concat_data(curriculum)

    train_data = curriculum.get_data_for_expertize()
    X = (train_data["x"], train_data.get("xt", None))
    y = train_data["y"]
    return X, y


def _concat_data(curriculum: Curriculum):
    """
    Stack every difficulty level into a single SPL batch.

    Reuses the levels the ``DifficultyMeasurer`` already loaded instead of
    requesting a second copy of the same arrays.  The query grid comes from
    the last level, as in the legacy implementation (all levels of the ODE
    dataset share the same grid).

    Args:
        curriculum (Curriculum): the curriculum whose ``DifficultyMeasurer``
            holds the loaded levels.
    Returns:
        tuple: ``((X_branch, x_trunk), Y)`` with one block per level.
    """
    dm = curriculum.DM
    X_branch = x_trunk = Y = None
    for level in dm.dataset.noise_levels:
        (x_branch, x_trunk), y = dm.dataset.get_data(level)
        if X_branch is None:
            X_branch, Y = x_branch, y
        else:
            X_branch = jnp.concatenate([X_branch, x_branch], axis=0)
            Y = jnp.concatenate([Y, y], axis=0)

    return (X_branch, x_trunk), Y


def _load_test_data(curriculum: Curriculum) -> tuple:
    """
    Load the test partition of the hardest level.

    Reuses the dataset instance built by the ``DifficultyMeasurer``, so heat's
    pre-loaded core data (when configured) is shared with the training levels.

    Args:
        curriculum (Curriculum): the curriculum holding the dataset instance.
    Returns:
        tuple: ``((x_branch, x_trunk), y)`` for the test partition.
    """
    return curriculum.DM.dataset.get_test_data()


def train(model, config: Config) -> tuple[TrainState, dict]:
    """
    General training function that handles different training strategies
    based on the configuration file.

    Args:
        model (nn.Module): The AI model to train (MLP or DeepONet).
        config (Config): The configuration object containing 
        training parameters.

    Returns:
        (state, metrics): A tuple containing the trained model state 
        and a dictionary of training metrics.
    """
    is_spl = config.curriculum.ts_type == "SPL"
    if is_spl:
        train_step_fn = partial(SPL_train_step, config=config)
    else:
        train_step_fn = partial(train_step, is_don=config.curriculum.is_don)

    curriculum = _build_curriculum(config)
    state = StateInitializer(config, model).create()
    if config.training.state is not None:
        state = config.training.state

    train_steper = jax.jit(train_step_fn, static_argnames=("apply_fn",))
    model_fn = jax.jit(model.apply)

    (x_Branch_test, xTrunk_test), y_test = _load_test_data(curriculum)
    x_Branch_test = curriculum.DM._norm_data(x_Branch_test)
    x_test = (x_Branch_test, xTrunk_test)
    eval_fn = partial(_eval_test, config=config, model_fn=model_fn, x_test=x_test, y_test=y_test)
    eval_fn = jax.jit(eval_fn, static_argnames=("model_fn", "config", "x_test", "y_test"))

    # Pre-normalize SPL data once (outside training loop)
    if is_spl:
        spl_X, spl_y = _build_batch(config, curriculum, epoch=0)
        spl_x_branch, spl_x_trunk = spl_X
        spl_x_branch = curriculum.DM._norm_data(spl_x_branch)
        spl_train_data = ((spl_x_branch, spl_x_trunk), spl_y)

    metrics_logger = MetricsLogger(config)
    best_val_loss = jnp.inf

    for epoch in range(config.training.num_epochs):
        curriculum.update_rule(epoch)

        # Create a rule that split lr by 2 every 1000 epochs
        if config.training.lr_scheduler == "byHalf":
            if epoch % config.training.lr_half_interval == 0 and epoch > 0:
                new_lr = config.training.learning_rate * (0.5)
                new_lr = max(new_lr, config.training.lr_min) 
                state = state.replace(
                    tx=optax.adamaxw(learning_rate=new_lr)
                )
            
                config.training.learning_rate = new_lr
                logger.debug("Learning rate updated @ epoch %d to: %.3e", 
                             epoch, new_lr)            

        tic = time()
        if is_spl:
            # Full-batch SPL: use pre-normalized data
            _, state, loss, v_star, lambda_t = train_steper(
                state=state,
                apply_fn=model_fn,                                                                                                  
                batch=spl_train_data,
                iteration=epoch,
            )
            tac = time() - tic
            if metrics_logger.should_log(epoch):
                val_loss = eval_fn(state=state)
                metrics_logger.log_spl(
                    epoch, lambda_t, loss, val_loss, v_star,
                )
                logger.debug("Time per iteration: %.3e seconds", tac)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = state
        else:
            X, y = _build_batch(config, curriculum, epoch)
            x_branch, x_trunk = X
            x_branch = curriculum.DM._norm_data(x_branch)
            key_train = jax.random.PRNGKey(config.training.seed + epoch)
            idx = BatchSampler(config).sample(key_train, x_branch, curriculum)
            batch = ((x_branch[idx], x_trunk), y[idx])
            _, state, loss = train_steper(state, model_fn, batch)
            tac = time() - tic
            if metrics_logger.should_log(epoch):
                val_loss = eval_fn(state=state)
                metrics_logger.log_predefined(
                    epoch, curriculum.TS.expertize, loss, val_loss,
                )
                logger.debug("Time per iteration: %.3e seconds", tac)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = state

    return best_state, {
        "train": metrics_logger.train_losses,
        "test": metrics_logger.test_losses,
        "config": config,
        "curriculum": curriculum,
        "logger": metrics_logger,
    }


def _eval_test(model_fn, state, x_test, y_test, config):
    """
    Evaluate the model on the test data.

    Args:
        model_fn: The model function.
        state: The current state of the model.
        x_test: The test input data.
        y_test: The test labels.
        config: The configuration object.

    Returns:
        float: The mean squared error of the predictions.
    """
    if config.curriculum.is_don:
        pred = model_fn({"params": state.params}, x_test[0], x_test[1])
    else:
        pred = model_fn({"params": state.params}, x_test[0])
    return jnp.mean((pred - y_test) ** 2)
