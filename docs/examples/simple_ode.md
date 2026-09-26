# Simple ODE — Antiderivative (DeepONet)

**Problem:** Learn the antiderivative operator `u(x) = ∫₀ˣ f(s) ds` from input function `f`.
**Model:** `DeepONet_MLP`
**Data:** `data/processed/mf_data_ode_new/` (4 fidelity levels)
**Notebook:** `examples/simple_ode.ipynb` (tracked in git)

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
        "type": "simple_ode",
        "noise_levels": [1, 2, 3, 4],   # 4 fidelity levels
        "num_samples": [100, 50, 25, 10]
    },
    "log": {"log_interval": 100},
    "case": {"name": "simple_ode_onepass"}
})
```

## Run

```python
from MFCL import get_config, DeepONet_MLP, train

model = DeepONet_MLP(branch_layers=[30]*3, trunk_layers=[30]*3)
state, metrics = train(model, config)
```

## Strategy Variants

```python
# Baby Step (growing pool)
"curriculum": {"dm_type": "baby_step", ...}

# Self-Paced Learning (full-batch)
"curriculum": {"ts_type": "SPL", "params": {"pacing": "hard", "initial_rate": 0.25, "t_end": 800}, ...}
```

## Data Levels

| Level (`noise_levels[i]`) | Description | Samples (default) |
|---------------------------|-------------|-------------------|
| 1 | Coarsest / easiest | 100 |
| 2 | Medium | 50 |
| 3 | Fine | 25 |
| 4 | Finest / hardest | 10 |

> **Note:** For PDE datasets, index 0 = coarsest (easiest). The curriculum progresses from index 0 → N-1.