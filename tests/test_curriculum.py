import pytest
import jax.numpy as jnp
from MFCL.curriculum import TrainingSchedule
from MFCL.config import get_config


@pytest.fixture
def config():
    raw = {
        "model": {"hidden_dim": 4, "output_dim": 1, "layers": 1},
        "training": {"batch_size": 4, "num_epochs": 100, 
                     "learning_rate": 0.001, "seed": 42},
        "curriculum": {
            "dm_type": "one_pass",
            "curriculum_rule": "linear",
            "ts_type": "predefined",
            "is_don": False,
            "params": {"curriculum_schedule": 25, 
                       "t_end": 80, "initial_rate": 0.5},
        },
        "dataset": {"type": "synthetic_regression", 
                    "noise_levels": [0.1, 0.2, 0.3, 0.4], 
                    "num_samples": [10, 10, 10, 10]},
        "log": {"log_interval": 10},
        "case": {"name": "test"},
    }
    return get_config(configPath=None, configDict=raw)


class TestTrainingSchedule:
    def test_initial_expertize(self, config):
        ts = TrainingSchedule(config)
        assert ts.expertize == 0

    def test_linear_schedule_start(self, config):
        ts = TrainingSchedule(config)
        ts.linear_schedule(epoch=0)
        assert ts.expertize == 0

    def test_linear_schedule_mid(self, config):
        ts = TrainingSchedule(config)
        ts.linear_schedule(epoch=50)
        assert ts.expertize == 2

    def test_linear_schedule_end(self, config):
        ts = TrainingSchedule(config)
        ts.linear_schedule(epoch=100)
        assert ts.expertize == 3

    def test_linear_schedule_beyond(self, config):
        ts = TrainingSchedule(config)
        ts.linear_schedule(epoch=200)
        assert ts.expertize == 3

    def test_discrete_schedule_step0(self, config):
        ts = TrainingSchedule(config)
        ts.discrete_schedule(epoch=0, step_size=25)
        assert ts.expertize == 0

    def test_discrete_schedule_step1(self, config):
        ts = TrainingSchedule(config)
        ts.discrete_schedule(epoch=25, step_size=25)
        assert ts.expertize == 1

    def test_discrete_schedule_beyond_n_levels(self, config):
        ts = TrainingSchedule(config)
        ts.discrete_schedule(epoch=200, step_size=25)
        assert ts.expertize == 3

    def test_exponential_schedule_start(self, config):
        ts = TrainingSchedule(config)
        ts.exponential_schedule(epoch=0)
        assert ts.expertize >= 0

    def test_exponential_schedule_end(self, config):
        ts = TrainingSchedule(config)
        ts.exponential_schedule(epoch=config.curriculum.params.t_end)
        assert ts.expertize == 3

    def test_exponential_schedule_never_negative(self, config):
        ts = TrainingSchedule(config)
        ts.exponential_schedule(epoch=0)
        assert ts.expertize >= 0

    def test_update_expertize_increments(self, config):
        ts = TrainingSchedule(config)
        ts.update_expertize()
        assert ts.expertize == 1

    def test_update_expertize_caps_at_max(self, config):
        ts = TrainingSchedule(config)
        ts.expertize = 3
        ts.update_expertize()
        assert ts.expertize == 3

    def test_reset_expertize(self, config):
        ts = TrainingSchedule(config)
        ts.update_expertize()
        ts.reset_expertize()
        assert ts.expertize == 0
