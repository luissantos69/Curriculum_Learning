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