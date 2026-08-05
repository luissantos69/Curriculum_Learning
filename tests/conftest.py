import jax
import jax.numpy as jnp
import flax.linen as nn
import pytest
from MFCL.config import get_config


class DummyMLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Dense(1)(x)


class DummyDeepONet(nn.Module):
    @nn.compact
    def __call__(self, branch_x, trunk_x):
        b = nn.Dense(4)(branch_x)
        t = nn.Dense(4)(trunk_x)
        return jnp.einsum("ip,np->in", b, t)


@pytest.fixture
def dummy_model():
    return DummyMLP()


@pytest.fixture
def don_model():
    return DummyDeepONet()


@pytest.fixture
def spl_config():
    raw = {
        "model": {"hidden_dim": 4, "output_dim": 1, "layers": 1},
        "training": {"batch_size": 4, "num_epochs": 10, "learning_rate": 0.001, "seed": 42},
        "curriculum": {
            "dm_type": "one_pass",
            "ts_type": "SPL",
            "curriculum_rule": "linear",
            "is_don": True,
            "params": {
                "curriculum_schedule": 10,
                "t_end": 10,
                "initial_rate": 0.1,
                "moving_average": 0.9,
                "expertise_0": 0.1,
                "final_percent": 0.8,
            },
        },
        "dataset": {"type": "synthetic_regression", "noise_levels": [0.1, 0.2], "num_samples": [4, 4]},
        "log": {"log_interval": 5},
        "case": {"name": "test"},
    }
    return get_config(configPath=None, configDict=raw)
