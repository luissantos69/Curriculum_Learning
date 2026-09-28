# Synthetic Regression (MLP)

**Problem:** 1D regression on `y = sin(x)` with configurable Gaussian noise.
**Model:** `MLP`
**Data:** Synthetic — no external files needed.
**Notebook:** `examples/simpleMLP.ipynb` (tracked in git)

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
        "num_epochs": 2000,
        "learning_rate": 1e-3,
        "seed": 42,
        "scaler": "none"
    },
    "curriculum": {
        "ts_type": "predefined",
        "dm_type": "one_pass",
        "curriculum_rule": "linear",
        "is_don": false,
        "params": {"curriculum_schedule": 100}
    },
    "dataset": {
        "type": "synthetic_regression",
        "noise_levels": [1, 2, 3],      # σ = 0.1, 0.25, 0.5
        "num_samples": [100, 100, 100]
    },
    "log": {"log_interval": 100},
    "case": {"name": "synthetic_mlp"}
})
```

## Run

```python
from MFCL import get_config, MLP, train

model = MLP(layers=[30, 30, 30], output_dim=1)
state, metrics = train(model, config)
```

## Strategy Variants

| Strategy | `dm_type` | `ts_type` | `curriculum_rule` |
|----------|-----------|-----------|-------------------|
| Single fidelity (baseline) | `one_pass` | `predefined` | `linear` (1 level) |
| One Pass (easy→hard) | `one_pass` | `predefined` | `linear` / `discrete` / `exponential` |
| Baby Step (growing pool) | `baby_step` | `predefined` | `linear` / `discrete` / `exponential` |
| Self-Paced Learning | `one_pass` | `SPL` | `linear` only |

For synthetic data, **index 0 = noisiest (hardest)** — opposite to PDE datasets where index 0 = coarsest (easiest). Adjust `noise_levels` order if you want easy→hard.

## Results

Four training strategies are compared: **One-Pass**, **Baby-Step**, **Single Fidelity**, and **Self-Paced Learning (SPL)**.

### **Training & Test Loss**

![Loss curves comparison](images/synthetic_regression_loss_curves.png)

### **L2 Relative Error Distribution**

![L2 error boxplot](images/synthetic_regression_boxplot.png)

### **Summary on the HF test dataset**

| Strategy | MSE Test Loss | Rel. L2 (%) (Mean) | Rel. L2 (%) (Std) | Rel. L2 (%) (Min) | Rel. L2 (%) (Max) |
|-----------------|-----------|-----------------|----------------|-----------------|----------------|
| **One-Pass** | 1.70e-01 | 3.495 | 2.759 | 0.190 | 7.319 |
| **Baby-Step** | 3.13e-01 | 1.419 | 1.468 | 0.374 | 5.731 |
| **Single Fidelity** | 5.99e-02 | 2.163 | 2.739 | 0.088 | 9.210 |
| **SPL** | 1.97e-01 | 5.609 | 4.940 | 0.033 | 12.817 |

!!! info "Observation"
    In this synthetic regression problem, Baby-Step achieves the lowest mean L2 error (1.419), followed by Single Fidelity (2.163) and One-Pass (3.495). SPL shows higher error due to the automatic pacing not being as well-suited for this simpler regression task.