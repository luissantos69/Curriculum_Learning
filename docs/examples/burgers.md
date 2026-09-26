# Burgers' Equation (DeepONet)

**Problem:** 1D + time viscous Burgers' equation — learn the solution operator mapping initial condition to velocity field over time.
**Model:** `DeepONet_MLP`
**Data:** `data/processed/mf_data_burgers/`
**Notebook:** `examples/burgers.ipynb` (tracked in git)

## Minimal Config

```python
config = get_config(configPath=None, configDict={
    "model": {
        "hidden_dim": 30,
        "layers": 3,
        "output_dim": 1
    },
    "training": {
        "batch_size": 32,
        "num_epochs": 5000,
        "learning_rate": 1e-4,
        "seed": 42,
        "scaler": "minmax_0_1"
    },
    "curriculum": {
        "ts_type": "predefined",
        "dm_type": "one_pass",
        "curriculum_rule": "linear",
        "is_don": true,
        "params": {"curriculum_schedule": 100}
    },
    "dataset": {
        "type": "burgers",
        "noise_levels": [1, 2, 3, 4],   # viscosity / resolution levels
        "num_samples": [100, 50, 25, 10]
    },
    "log": {"log_interval": 100},
    "case": {"name": "burgers_onepass"}
})
```

## Run

```python
from MFCL import get_config, DeepONet_MLP, train

model = DeepONet_MLP(branch_layers=[30]*3, trunk_layers=[30]*3)
state, metrics = train(model, config)
```

## Data Levels

Burgers uses viscosity/resolution as fidelity:

| Level | Viscosity / Resolution | Description |
|-------|------------------------|-------------|
| 1 | High viscosity / coarse | Easiest (smoother) |
| 2 | Medium | |
| 3 | Lower viscosity / finer | |
| 4 | Low viscosity / finest | Hardest (shock formation) |

## Notes

- Requires `data/processed/mf_data_burgers/` with precomputed `.npz` files.
- Notebook `examples/burgers.ipynb` is tracked in git and runnable.
- Downscaling logic for coarser levels is handled in `data/datasets/burgers.py`.