import pytest
from pydantic import ValidationError
from MFCL.config import Config, get_config


def test_config_from_dict():
    raw = {
        "model": {"hidden_dim": 32, "output_dim": 2, "layers": 4},
        "training": {"batch_size": 64, "num_epochs": 500, "learning_rate": 0.01, "seed": 7},
        "curriculum": {"dm_type": "baby_step", "curriculum_rule": "discrete", "is_don": False},
        "dataset": {"type": "synthetic_regression", "noise_levels": [0.1, 0.5], "num_samples": [50, 50]},
        "log": {"save_dir": "tests/", "log_interval": 50},
        "case": {"name": "test_case"},
    }
    config = get_config(configPath=None, configDict=raw)
    assert config.model.hidden_dim == 32
    assert config.model.output_dim == 2
    assert config.model.layers == 4
    assert config.training.batch_size == 64
    assert config.training.num_epochs == 500
    assert config.training.learning_rate == 0.01
    assert config.training.seed == 7
    assert config.curriculum.dm_type == "baby_step"
    assert config.curriculum.curriculum_rule == "discrete"
    assert config.curriculum.is_don is False
    assert config.dataset.type == "synthetic_regression"
    assert config.dataset.noise_levels == [0.1, 0.5]
    assert config.dataset.num_samples == [50, 50]


def test_config_defaults():
    minimal = {
        "model": {"hidden_dim": 10, "output_dim": 1},
        "training": {"num_epochs": 2},
        "curriculum": {},
        "dataset": {"type": "synthetic_regression", "noise_levels": [0.1]},
        "log": {},
        "case": {},
    }
    config = get_config(configPath=None, configDict=minimal)
    assert config.training.batch_size == 32
    assert config.training.learning_rate == 0.001
    assert config.curriculum.dm_type == "one_pass"
    assert config.curriculum.curriculum_rule == "linear"
    assert config.log.log_interval == 100


def test_config_invalid_dm_type():
    raw = {
        "model": {"hidden_dim": 10, "output_dim": 1},
        "training": {"num_epochs": 2},
        "curriculum": {"dm_type": "invalid_type"},
        "dataset": {"type": "synthetic_regression", "noise_levels": [0.1]},
        "log": {},
        "case": {},
    }
    with pytest.raises(ValidationError):
        get_config(configPath=None, configDict=raw)


def test_config_invalid_curriculum_rule():
    raw = {
        "model": {"hidden_dim": 10, "output_dim": 1},
        "training": {"num_epochs": 2},
        "curriculum": {"curriculum_rule": "invalid_rule"},
        "dataset": {"type": "synthetic_regression", "noise_levels": [0.1]},
        "log": {},
        "case": {},
    }
    with pytest.raises(ValidationError):
        get_config(configPath=None, configDict=raw)


def test_config_missing_required():
    with pytest.raises(ValidationError):
        get_config(configPath=None, configDict={})
