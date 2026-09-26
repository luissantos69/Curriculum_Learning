# Configuration Reference

MFCL uses a single Pydantic `Config` object loaded via `get_config()`. All sections are validated at load time.

## Loading a Configuration

```python
from MFCL import get_config

# From YAML file
config = get_config(configPath="path/to/config.yaml")

# From dict (for programmatic runs)
config = get_config(configPath=None, configDict={...})

# Mixed: YAML base + dict overrides
config = get_config(configPath="base.yaml", configDict={"training": {"num_epochs": 5000}})
```

## Top-Level Sections

```python
Config(
    model: ModelConfig
    training: TrainingConfig
    curriculum: CurriculumConfig
    dataset: DatasetConfig
    log: LogConfig
    case: CaseConfig
)
```

---

## `model: ModelConfig`

| Field | Type | Default | Effect |
|-------|------|---------|--------|
| `hidden_dim` | int | 20 | neurons per hidden layer (you build the layer list as `[hidden_dim] * layers`) |
| `output_dim` | int | 1 | output dimension of the last layer |
| `layers` | int | 3 | number of hidden layers in branch **and** trunk (or in the MLP) |

---

## `training: TrainingConfig`

| Field | Type | Default | Effect |
|-------|------|---------|--------|
| `batch_size` | int | 32 | mini-batch size for **predefined** training (ignored by SPL, which is full-batch) |
| `num_epochs` | int | 1000 | number of gradient steps (1 step = 1 epoch) |
| `learning_rate` | float | 0.001 | AdamW learning rate |
| `lr_scheduler` | `static` \| `byHalf` | `static` | `byHalf` halves LR every `lr_half_interval` epochs, floored at `lr_min` |
| `lr_half_interval` | int | 1000 | period of the halving scheduler |
| `lr_min` | float | 1e-5 | lower bound for the halved LR |
| `seed` | int | 42 | PRNG key for weights **and** batch sampling (`seed + epoch`) |
| `state` | Any | `None` | if not `None`, replaces the freshly initialised `TrainState` (warm start / resumption) |
| `scaler` | see below | `minmax_0_1` | branch-input normalisation strategy |

### `scaler` options

| Value | Description |
|-------|-------------|
| `minmax_0_1` | scale to [0, 1] |
| `minmax_1_1` | scale to [-1, 1] |
| `standard` | zero mean, unit variance |
| `none` | no scaling |

---

## `curriculum: CurriculumConfig`

| Field | Type | Default | Used by | Effect |
|-------|------|---------|---------|--------|
| `dm_type` | `baby_step` \| `one_pass` | `one_pass` | predefined | data delivery strategy |
| `ts_type` | `predefined` \| `SPL` | `predefined` | — | schedule-driven vs. self-paced |
| `curriculum_rule` | `linear` \| `discrete` \| `exponential` | `linear` | both | expertise schedule |
| `is_don` | bool | `True` | both | operator-network call signature |
| `is_mionet` | bool | `False` | both | use the MIONet state initialiser |

### `curriculum.params: CurriculumParams`

| Field | Type | Default | Used by | Effect |
|-------|------|---------|---------|--------|
| `curriculum_schedule` | int | 1000 | predefined + `discrete` | epochs per level |
| `t_end` | int | 800 | predefined + `exponential`, **and SPL** | horizon over which expertise/λ grows |
| `initial_rate` | float | 0.25 | predefined + `exponential`, **and SPL** | starting rate `λ₀ ∈ (0,1]` |
| `pacing` | `hard` \| `soft-linear` | `hard` | SPL | sample weighting scheme |
| `expertise_0` | float | 10.0 | **nothing** | declared, never read |
| `final_percent` | float | 0.8 | **nothing** | declared, never read |
| `moving_average` | float | 0.9 | **nothing** | declared, never read |
| `root_p` | float | 2.0 | **nothing** | declared, only referenced in commented code |

> **Note:** `expertise_0`, `final_percent`, `moving_average`, `root_p` are validated but unused — they create the false impression that SPL is driven by them, while it actually uses `initial_rate`/`t_end` + `pacing`.

---

## `dataset: DatasetConfig`

| Field | Type | Default | Effect |
|-------|------|---------|--------|
| `type` | str | `simple_ode` | registered dataset name (`available_datasets()`) |
| `noise_levels` | list[float \| int] | `[1, 2, 3, 4]` | fidelity levels; length = number of curriculum stages |
| `num_samples` | int \| list[int] | `[100, 50, 25, 10]` | samples per level (int = same for all; list = per-level) |
| `options` | dict[str, Any] | `{}` | dataset-specific extra args (e.g., `{"Gt": 64}` for heat) |

---

## `log: LogConfig`

| Field | Type | Default | Effect |
|-------|------|---------|--------|
| `save_dir` | str | `results/` | output directory for checkpoints & logs |
| `log_interval` | int | 100 | epochs between test evaluation & logging |

---

## `case: CaseConfig`

| Field | Type | Default | Effect |
|-------|------|---------|--------|
| `name` | str | `default` | run identifier (used in output paths) |

---

## YAML Example

```yaml
model:
  hidden_dim: 30
  layers: 3
  output_dim: 1

training:
  batch_size: 32
  num_epochs: 5000
  learning_rate: 1e-4
  seed: 42
  scaler: minmax_0_1

curriculum:
  ts_type: predefined
  dm_type: one_pass
  curriculum_rule: linear
  is_don: true
  is_mionet: false
  params:
    curriculum_schedule: 100

dataset:
  type: simple_ode
  noise_levels: [1, 2, 3, 4]
  num_samples: [100, 50, 25, 10]

log:
  log_interval: 100

case:
  name: run_01
```