# MFCL — Multifidelity Curriculum Learning

A plug-and-play framework for training neural operators and ML models using multifidelity curriculum learning strategies.

**Author:** [Luis Felipe dos Santos Ribeiro](mailto:luissantos@tecgraf.puc-rio.br)

---

## Overview

Curriculum learning (CL) is a training strategy that presents data in a meaningful order — from easy to hard — to improve convergence and generalization. This framework implements multiple CL algorithms for neural operators and general ML models, leveraging multifidelity data to build curricula.

## Implemented Methods

| Method | Type | Status |
|---|---|---|
| **One Pass** | Predefined CL | Done |
| **Baby Step** | Predefined CL | Done |
| **Self-Paced Learning (SPL)** | Automatic CL | MVP done |

## Validated Problems

| Problem | Domain | Model Type |
|---|---|---|
| Synthetic Regression | 1D | MLP |
| Simple ODE (Antiderivative) | 1D | DeepONet |
| Darcy Flow | 2D | DeepONet |
| Heat Equation | 2D + time | DeepONet |
| Burgers' Equation | 1D + time | DeepONet |

## Future Work

- Full validation of SPL on all predefined CL problems
- Application to physics-informed neural networks (PINNs) and physics-informed neural operators (PINOs)

---

## Project Structure

```
Curriculum_Learning/
├── src/
│   └── MFCL/                      # Core package
│       ├── __init__.py             # Public API exports
│       ├── config.py               # Pydantic config models
│       ├── curriculum.py           # Curriculum orquestration & schedulers
│       ├── data.py                 # Data loading (synthetic regression, ODE, Darcy, Heat, Burgers)
│       ├── model.py                # MLP and DeepONet architectures
│       ├── trainer.py              # Training loop with curriculum learning
│       ├── train_step.py           # Gradient step for MLP models
│       ├── train_step_DoN.py       # Gradient step for DeepONet models
│       ├── train_step_SPL.py       # SPL-specific training step & loss
│       ├── run.py                  # Experiment entry point
│       └── utils.py                # Plotting and data utilities
├── tests/                          # Unit tests
│   ├── test_config.py
│   ├── test_curriculum.py
│   ├── test_data.py
│   ├── test_imports.py
│   ├── test_models.py
│   ├── test_train.py
│   └── test_train_step.py
├── experiments/                    # Experiment scripts and YAML configs (Private!)
│   ├── _experiment_1.py
│   ├── base_config.yaml
│   ├── base_config_2.yaml
│   ├── base_config_3.yaml
│   └── base_config_SPL.yaml
├── data/                           # (Private - soma data is provided upon author requesting!)
│   ├── gen/                        # Generated data scripts
│   ├── processed/                  # Preprocessed datasets (ODE, Darcy, Heat, Burgers)
│   └── raw/                        # Raw input data
├── pyproject.toml                  # Package metadata and dependencies
├── requirements.txt
├── README.md
└── TODO.md
```

## Author

[Luis Felipe dos Santos Ribeiro](mailto:luissantos@tecgraf.puc-rio.br)