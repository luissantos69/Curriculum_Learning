import pytest
import jax
import jax.numpy as jnp
from MFCL.model import DeepONet_MLP
from MFCL.trainer import train
from MFCL.config import get_config

@pytest.fixture
def minimal_config():
    return {
        "model": {"hidden_dim": 4, "layers": 1, "output_dim": 1},
        "training": {
            "batch_size": 4,
            "num_epochs": 10,
            "learning_rate": 0.001,
            "seed": 42,
            "state": None,
        },
        "curriculum": {
            "dm_type": "one_pass",
            "curriculum_rule": "linear",
            "ts_type": "predefined",
            "is_don": True,
            "params": {"curriculum_schedule": 10, "t_end": 10, "initial_rate": 0.5},
        },
        "dataset": {
            "type": "simple_ode",
            "noise_levels": [1, 2],
            "num_samples": [4, 4],
        },
        "log": {"save_dir": "", "log_interval": 5},
        "case": {"name": "test"},
    }


@pytest.fixture
def tiny_model():
    return DeepONet_MLP(branch_layers=[4], trunk_layers=[4])


def test_DoN_should_run_without_errors_os(minimal_config, tiny_model):
    minimal_config = get_config(configDict=minimal_config, 
                                configPath=None)
    state, logs = train(tiny_model, minimal_config)
    
    assert state is not None
    assert hasattr(state, "params")
    assert "train" in logs
    assert "test" in logs
    assert len(logs["train"]) > 0


def test_DoN_should_run_without_errors_bs(minimal_config, tiny_model):
    minimal_config = get_config(configDict=minimal_config, 
                                configPath=None)
    minimal_config.curriculum.dm_type = "baby_step"
    state, logs = train(tiny_model, minimal_config)
    
    assert state is not None
    assert hasattr(state, "params")
    assert "train" in logs
    assert "test" in logs
    assert len(logs["train"]) > 0


def test_DoN_should_run_without_errors_spl(minimal_config, tiny_model):
    minimal_config = get_config(configDict=minimal_config, 
                                configPath=None)
    minimal_config.curriculum.dm_type = "one_pass"
    minimal_config.curriculum.ts_type = "SPL"
    state, logs = train(tiny_model, minimal_config)
    
    assert state is not None
    assert hasattr(state, "params")
    assert "train" in logs
    assert "test" in logs
    assert len(logs["train"]) > 0