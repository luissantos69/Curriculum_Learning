from functools import partial
from time import time
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
import optax
from sklearn import dummy
from .curriculum import Curriculum, TrainingSchedule, DifficultyMeasurer
from .data import get_data
from .config import Config

SHAPES = {
    "simple_ode":       {"branch": (1, 100), "trunk": (1, 1)},
    "darcy":            {"branch": (1, 512), "trunk": (1, 1)},
    "heat":             {"branch": (1, 1),   "trunk": (1, 3)},
    "burgers":          {"branch": (1, 64),  "trunk": (1, 2)},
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
        return self._init_deeponet()

    def _init_mlp(self):
        dummy = jnp.empty((1, self.config.model.hidden_dim))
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


class BatchSampler:
    def __init__(self, config: Config):
        self.config = config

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
        noise_levels = self.config.dataset.noise_levels
        numberOfLevels = len(noise_levels)
        num_samples = self.config.dataset.num_samples
        if isinstance(num_samples, int):
            num_samples = numberOfLevels * [num_samples]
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


        # p = jnp.concatenate([jnp.ones(c) / total for c in totalSamplesCounts])
        # idx = jax.random.choice(key, 
        #                         x_branch.shape[0], 
        #                         shape=(batchSize,), 
        #                         replace=False, p=p)
        # return idx


class MetricsLogger:
    def __init__(self, config: Config):
        self.log_interval = config.log.log_interval
        self.train_losses = []
        self.test_losses = []

    def should_log(self, epoch):
        return epoch % self.log_interval == 0

    def log_spl(self, epoch, lambda_t, loss, test_loss, loss_memory, v_memory, idx, v_batch):
        v_memory = v_memory.at[idx].set(v_batch)
        loss_clean = loss_memory[~jnp.isinf(loss_memory)]
        avg_loss = jnp.mean(loss_clean ** 2)
        self._print(epoch, lambda_t, avg_loss, test_loss)
        self.train_losses.append(loss_memory)
        self.test_losses.append(test_loss)
        return v_memory

    def log_predefined(self, epoch, expertise, loss, test_loss):
        self._print(epoch, expertise, loss, test_loss)
        self.train_losses.append(loss)
        self.test_losses.append(test_loss)

    def _print(self, epoch, level, loss, test_loss):
        print(f"Epoch {epoch}, Curriculum Level {level:.1f}, Loss: {loss:.4e}, Test {test_loss:.4e} \n")


def _build_curriculum(config):
    dm = DifficultyMeasurer(config)
    ts = TrainingSchedule(config, difficulty_measurer=dm)
    cl = Curriculum(config, training_scheduler=ts, difficulty_measurer=dm)
    return cl


def _build_batch(config, curriculum, epoch):
    if config.curriculum.ts_type == "SPL":
        train_data = get_data(
            name=config.dataset.type,
            noise_level=config.dataset.noise_levels[0],
            num_samples=config.dataset.num_samples,
            test=False,
        )
        (x_branch, x_trunk), y = train_data
        return (x_branch, x_trunk), y

    train_data = curriculum.get_data_for_expertize()
    X = (train_data["x"], train_data.get("xt", None))
    y = train_data["y"]
    return X, y


def _load_test_data(config):
    n_s = config.dataset.num_samples
    num_samples = n_s if isinstance(n_s, int) else n_s[-1]
    test_data = get_data(
        name=config.dataset.type,
        noise_level=config.dataset.noise_levels[-1],
        num_samples=num_samples,
        test=True,
    )
    (s, x), u = test_data
    return (s, x), u


def train(model, config: Config):

    if config.curriculum.is_don:
        if config.curriculum.ts_type == "SPL":
            from .train_step_SPL import SPL_train_step_DON as train_step_fn
        else:
            from .train_step_DoN import train_step as train_step_fn
    else:
        from .train_step import train_step as train_step_fn


    curriculum = _build_curriculum(config)
    key = jax.random.PRNGKey(config.training.seed)

    state = StateInitializer(config, model).create()
    if config.training.state is not None:
        state = config.training.state

    if config.curriculum.ts_type == "SPL":
        train_step_fn = partial(train_step_fn, config=config)

    train_steper = jax.jit(train_step_fn, static_argnames=("apply_fn",))
    model_fn = jax.jit(model.apply)

    x_test, y_test = _load_test_data(config)

    if config.curriculum.ts_type == "SPL":
        spl_train_data = _build_batch(config, curriculum, epoch=0)
        N = config.dataset.num_samples
        if isinstance(N, list):
            N = sum(N)
        loss_memory = jnp.full((N,), jnp.inf)
        v_memory = jnp.zeros((N,))

    logger = MetricsLogger(config)
    v_mem_log, loss_mem_log = [], []

    for epoch in range(config.training.num_epochs):
        curriculum.update_rule(epoch)

        X, y = _build_batch(config, curriculum, epoch)
        x_branch, x_trunk = X
        bs = min(config.training.batch_size, x_branch.shape[0])
        key_train = jax.random.PRNGKey(config.training.seed + epoch)

        idx = BatchSampler(config).sample(key_train, x_branch, curriculum)
        batch = ((x_branch[idx], x_trunk), y[idx])

        tic = time()
        if config.curriculum.ts_type == "SPL":
            _, state, loss_memory, loss, lambda_t, v_batch, _, _ = train_steper(
                state=state,
                apply_fn=model_fn,
                batch=batch,
                iteration=epoch,
                batch_idx=idx,
                loss_memory=loss_memory,
            )
            tac = time() - tic
            if logger.should_log(epoch):
                v_memory = logger.log_spl(
                    epoch, lambda_t, loss, _eval_test(model_fn, state, x_test, y_test, config),
                    loss_memory, v_memory, idx, v_batch,
                )
                v_mem_log.append(v_memory)
                loss_mem_log.append(loss_memory)
                print(f"time per epoch: {tac:.4f} seconds")
        else:
            _, state, loss = train_steper(state, model_fn, batch)
            tac = time() - tic
            if logger.should_log(epoch):
                logger.log_predefined(
                    epoch, curriculum.TS.expertize, loss,
                    _eval_test(model_fn, state, x_test, y_test, config),
                )
                print(f"time per epoch: {tac:.4f} seconds")

    return state, {
        "train": logger.train_losses,
        "test": logger.test_losses,
        "v_memory": v_mem_log,
        "loss_memory": loss_mem_log,
        "config": config,
    }


def _eval_test(model_fn, state, x_test, y_test, config):
    if config.curriculum.is_don:
        pred = model_fn({"params": state.params}, x_test[0], x_test[1])
    else:
        pred = model_fn(state.params, x_test)
    return jnp.mean((pred - y_test) ** 2)
