# Simple ODE — Self-Paced Learning (DeepONet)

**Problem:** Same antiderivative operator as [Simple ODE](simple_ode.md), but using Self-Paced Learning where the model selects its own samples based on current loss.
**Model:** `DeepONet_MLP`
**Data:** `data/processed/mf_data_ode_new/`
**Notebook:** `examples/simple_ode_spl.ipynb` (tracked in git)

## SPL Config

```python
config = get_config(configPath=None, configDict={
    "model": {
        "hidden_dim": 30,
        "layers": 3,
        "output_dim": 1
    },
    "training": {
        "batch_size": 32,              # ignored (SPL is full-batch)
        "num_epochs": 5000,
        "learning_rate": 1e-4,
        "seed": 42,
        "scaler": "minmax_0_1"
    },
    "curriculum": {
        "ts_type": "SPL",
        "dm_type": "one_pass",         # required but not used by SPL
        "curriculum_rule": "linear",   # only 'linear' supported for SPL
        "is_don": true,
        "params": {
            "pacing": "hard",          # 'hard' or 'soft-linear'
            "initial_rate": 0.25,
            "t_end": 800
        }
    },
    "dataset": {
        "type": "simple_ode_spl",      # SPL-ready variant
        "noise_levels": [1, 2, 3, 4],
        "num_samples": [100, 50, 25, 10]
    },
    "log": {"log_interval": 100},
    "case": {"name": "simple_ode_spl"}
})
```

## Run

```python
from MFCL import get_config, DeepONet_MLP, train

model = DeepONet_MLP(branch_layers=[30]*3, trunk_layers=[30]*3)
state, metrics = train(model, config)
```

## SPL-Specific Parameters

| Param | Values | Description |
|-------|--------|-------------|
| `pacing` | `hard` \| `soft-linear` | `hard`: binary sample inclusion; `soft-linear`: linear weight ramp |
| `initial_rate` | float (0,1] | Starting fraction of easiest samples |
| `t_end` | int | Epochs over which rate grows to 1.0 |

## Notes

- SPL runs **full-batch** (all available data each step) — `batch_size` is ignored.
- Only `curriculum_rule: linear` works with SPL; `discrete`/`exponential` raise `ValueError`.
- Expertise grows as `λ(t) = initial_rate + (1 - initial_rate) * (t / t_end)` clipped to 1.0.
- `dataset.type: simple_ode_spl` uses the same data as `simple_ode` but exposes all levels upfront for SPL's sample selection.

## Results

Two strategies are compared: **Self-Paced Learning (SPL)** and **Single Fidelity** (baseline).

### SPL Weight Evolution

![SPL weights heatmap](images/simple_ode_spl_weights.png)

The heatmap shows which samples SPL selects over training iterations. White (weight=1) means selected, black (weight=0) means excluded. SPL progressively includes more samples as training advances.

### Training & Test Loss

![Loss curves comparison](images/simple_ode_spl_loss_curves.png)

### L2 Relative Error Distribution

![L2 error histogram](images/simple_ode_spl_histogram.png)

![L2 error boxplot](images/simple_ode_spl_boxplot.png)

### Summary on the HF test dataset

| Strategy | MSE Test Loss | Rel. L2 (%) (Mean) | Rel. L2 (%) (Std) | Rel. L2 (%) (Min) | Rel. L2 (%) (Max) |
|-----------------|-----------|-----------------|----------------|-----------------|----------------|
| **SPL** | 1.83e-02 | 3.575 | 3.049 | 0.216 | 24.379 |
| **Single Fidelity** | 9.67e-02 | 4.814 | 4.238 | 0.220 | 31.066 |

!!! success "Key takeaway"
    SPL achieves ~5x lower test loss and ~26% lower mean L2 error than Single Fidelity, demonstrating the benefit of automatic sample selection on the antiderivative problem.