from numpy.ma import is_mask
import yaml
from pydantic import BaseModel
from typing import Literal, Any


class CurriculumParams(BaseModel):
    curriculum_schedule: int = 1000
    # TODO -> To make that L_0 and T_G be a single parameter (eliminate the corresponding pair) independent of predCL or SPL; 
    t_end: int = 800
    initial_rate: float = 0.25
    expertise_0: float = 10.0
    final_percent: float = 0.8
    moving_average: float = 0.9
    root_p: float = 2.0
    pacing: Literal["hard", "soft-linear"] = "hard"


class CurriculumConfig(BaseModel):
    dm_type: Literal["baby_step", "one_pass"] = "one_pass"
    ts_type: Literal["predefined", "SPL"] = "predefined"
    curriculum_rule: Literal["linear", "discrete", "exponential"] = "linear"
    is_don: bool = True
    is_mionet: bool = False
    params: CurriculumParams = CurriculumParams()


class TrainingConfig(BaseModel):
    batch_size: int = 32
    num_epochs: int = 1000
    learning_rate: float = 0.001
    lr_scheduler: Literal["static", "byHalf"] = 'static'
    lr_half_interval: int = 1000
    lr_min: float = 1e-5
    seed: int = 42
    state: Any = None
    scaler: Literal["minmax_0_1", "standard", "none", "minmax_1_1"] = 'minmax_0_1'


class DatasetConfig(BaseModel):
    type: str = "simple_ode"
    noise_levels: list[float | int] = [1, 2, 3, 4]
    num_samples: int | list[int] = [100, 50, 25, 10]
    options: dict[str, Any] = {}


class ModelConfig(BaseModel):
    hidden_dim: int = 20
    output_dim: int = 1
    layers: int = 3


class LogConfig(BaseModel):
    save_dir: str = "results/"
    log_interval: int = 100


class CaseConfig(BaseModel):
    name: str = "default"


class Config(BaseModel):
    model: ModelConfig
    training: TrainingConfig
    curriculum: CurriculumConfig
    dataset: DatasetConfig
    log: LogConfig
    case: CaseConfig



def get_config(configPath: str, configDict: dict = None) -> Config:
    
    if configDict is not None:
        return Config(**configDict)
    else:
        if configPath is None:
            raise ValueError("Either configPath or configDict must be provided.")
        else:
            with open(configPath, 'r') as f:
                raw = yaml.safe_load(f)
            return Config(**raw)