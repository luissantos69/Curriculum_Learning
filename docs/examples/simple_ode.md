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

## Results

Three training strategies are compared: **One-Pass** (predefined curriculum), **Baby-Step** (predefined curriculum with growing pool), and **Single Fidelity** (trained only on highest-fidelity data).

### Training & Test Loss

![Loss curves comparison](images/simple_ode_loss_curves.png)

Both curriculum strategies (One-Pass and Baby-Step) converge to a test loss of ~3e-02, while Single Fidelity plateaus at ~3.8e-01 — an order of magnitude worse.

### L2 Relative Error Distribution

![L2 error histogram](images/simple_ode_histogram.png)

![L2 error boxplot](images/simple_ode_boxplot.png)

### Summary on the HF test dataset

| Strategy | MSE Test Loss | Rel. L2 (%) (Mean) | Rel. L2 (%) (Std) | Rel. L2 (%) (Min) | Rel. L2 (%) (Max) |
|-----------------|-----------|-----------------|----------------|-----------------|----------------|
| **One-Pass** | 3.01e-02 | 8.487 | 8.629 | 0.284 | 75.286 |
| **Baby-Step** | 3.12e-02 | 9.430 | 9.411 | 0.269 | 76.294 |
| **Single Fidelity** | 3.77e-01 | 16.295 | 16.716 | 0.242 | 127.656 |

!!! success "Key takeaway"
    Curriculum learning strategies (One-Pass and Baby-Step) achieve significantly better generalization than Single-Fidelity (HF)standard training, with ~2x lower mean L2 error and ~12x lower test loss.