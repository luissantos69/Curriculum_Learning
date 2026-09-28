# MFCL — Multifidelity Curriculum Learning Toolkit

A plug-and-play framework for training neural operators and ML models using multi-fidelity curriculum learning strategies.

**Author:** [Luis Felipe dos Santos Ribeiro](mailto:englfsantosr@gmail.com)

**Version:** 1.2.0 — **License:** [MIT](https://github.com/luissantos69/Curriculum_Learning/blob/main/LICENSE) — **Changelog:** [CHANGELOG.md](https://github.com/luissantos69/Curriculum_Learning/blob/main/CHANGELOG.md)

---

## Overview

Curriculum learning (CL) is a training strategy that presents data in a meaningful order — from easy to hard — to improve training convergence and the model's generalization. This toolkit provide a set of methods comprising multiple CL algorithms (one-pass, baby-step and Self-Paced Learning) for developing neural operators and general ML models, leveraging multi-fidelity data within the training loop.

### Implemented Methods

| Method | Type | Status |
|--------|------|--------|
| **One-Pass** | Predefined CL | ✅ Done |
| **Baby-Step** | Predefined CL | ✅ Done |
| **Self-Paced Learning (SPL)** | Automatic CL | ✅ Done |

### Example Problems

| Problem | Domain | Model Type | Curriculum |
|---------|--------|------------|------------|
| Synthetic Regression | 1D | MLP | Predefined CL |
| Simple ODE (Antiderivative) | 1D | DeepONet | Predefined CL |
| Burgers' Equation | 1D + time | DeepONet | Predefined CL |
| Simple ODE (Antiderivative) | 1D | DeepONet | Automatic CL |

---

## Quick Start

```bash
# 1. Create environment
python -m venv ._venv_cl
# Windows
.\._venv_cl\Scripts\activate
# Linux/macOS
source ._venv_cl/bin/activate

# 2. Install in editable mode
pip install -e ".[dev]"

# 3. Verify
python -c "import MFCL; print(MFCL.__all__)"
pytest tests -q
```

```python
# Minimal training skeleton
from MFCL import get_config, DeepONet_MLP, train

config = get_config(configPath=None, configDict={
    "model":     {"hidden_dim": 30, "layers": 3, "output_dim": 1},
    "training":  {"batch_size": 32, "num_epochs": 5000,
                  "learning_rate": 1e-4, "seed": 42, "scaler": "minmax_0_1"},
    "curriculum": {"ts_type": "predefined", "dm_type": "one_pass",
                   "curriculum_rule": "linear", "is_don": True,
                   "params": {"curriculum_schedule": 100}},
    "dataset":   {"type": "simple_ode",
                  "noise_levels": [1, 2, 3, 4],
                  "num_samples": [100, 50, 25, 10]},
    "log":       {"log_interval": 100},
    "case":      {"name": "run_01"},
})

model = DeepONet_MLP(branch_layers=[30]*3, trunk_layers=[30]*3)
state, metrics = train(model, config)
```

---

## Navigation

- [Getting Started](getting-started/index.md) — installation, verification, first run
- [Configuration](configuration/index.md) — full configuration reference
- [API Reference](api/index.md) — complete public API documentation
- [Examples](examples/index.md) — worked examples for each validated problem