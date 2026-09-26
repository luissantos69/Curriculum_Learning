# Getting Started

## Requirements

| Item | Value |
|------|-------|
| Python | ≥ 3.10 (tested on 3.12.10) |
| OS | Windows for data-loading paths; any OS for synthetic data and unit tests |
| GPU/TPU | Optional — JAX falls back to CPU (TPU plugin warning on Windows is harmless) |
| Disk | ~200 MB for `data/processed` (not in git) |

## Installation

```bash
# From the repository root
python -m venv ._venv_cl
# Windows
.\._venv_cl\Scripts\activate
# Linux / macOS
source ._venv_cl/bin/activate

# Install package + dev tools (pytest, ruff, mypy)
pip install -e ".[dev]"

# For documentation tooling (optional)
pip install -e ".[docs]"
```

## Verification

```bash
# Import test
python -c "import MFCL; print(MFCL.__all__)"
# Expected: ['get_config', 'get_data', 'Curriculum', 'TrainingSchedule', 'DifficultyMeasurer', 'MLP', 'DeepONet_MLP', 'train']

# Run tests
pytest tests -q
# Expected: 46 passed in ~9s (3 tests need data/processed and will be skipped without it)
```

## First Run — MLP on Synthetic Regression (no external data)

```python
from MFCL import get_config, MLP, train

config = get_config(configPath=None, configDict={
    "model":     {"hidden_dim": 30, "layers": 3, "output_dim": 1},
    "training":  {"batch_size": 32, "num_epochs": 2000,
                  "learning_rate": 1e-3, "seed": 42, "scaler": "none"},
    "curriculum": {"ts_type": "predefined", "dm_type": "one_pass",
                   "curriculum_rule": "linear", "is_don": False,
                   "params": {"curriculum_schedule": 100}},
    "dataset":   {"type": "synthetic_regression",
                  "noise_levels": [1, 2, 3],
                  "num_samples": [100, 100, 100]},
    "log":       {"log_interval": 100},
    "case":      {"name": "synthetic_mlp"},
})

model = MLP(layers=[30, 30, 30], output_dim=1)
state, metrics = train(model, config)
```

## Strategy Selection Table

| I want… | `ts_type` | `dm_type` | `is_don` | `is_mionet` | dataset |
|---------|-----------|-----------|----------|-------------|---------|
| MLP regression baseline | `predefined` | `one_pass` | `false` | `false` | `synthetic_regression` |
| Easy→hard with growing pool | `predefined` | `baby_step` | `true` | `false` | any PDE/ODE |
| Easy→hard, fixed pool per stage | `predefined` | `one_pass` | `true` | `false` | any PDE/ODE |
| Model picks its own samples | `SPL` | `one_pass` | `true` | `false` | any PDE/ODE |
| Two-input operator (HF data) | `predefined`/`SPL` | `baby_step` | `true` | **`true`** | `hydraulic_fracture` |
| No curriculum (single fidelity) | `predefined` | `one_pass` | — | — | one-element `noise_levels` |

## Next Steps

- [Configuration Reference](../configuration/index.md) — all config fields explained
- [API Reference](../api/index.md) — complete public API
- [Examples](../examples/index.md) — worked examples per problem