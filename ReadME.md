# MFCL — Multifidelity Curriculum Learning

A plug-and-play framework for training neural operators and ML models using multifidelity curriculum learning strategies.

**Author:** [Luis Felipe dos Santos Ribeiro](mailto:luissantos@tecgraf.puc-rio.br)

**Version:** 1.2.0 · **License:** [MIT](LICENSE) · **Changelog:** [CHANGELOG.md](CHANGELOG.md)

---

## Overview

Curriculum learning (CL) is a training strategy that presents data in a meaningful order — from easy to hard — to improve convergence and generalization. This framework implements multiple CL algorithms for neural operators and general ML models, leveraging multifidelity data to build curricula.

## Implemented Methods

| Method | Type | Status |
|---|---|---|
| **One Pass** | Predefined CL | Done |
| **Baby Step** | Predefined CL | Done |
| **Self-Paced Learning (SPL)** | Automatic CL | MVP done |

## Example Problems

| Problem | Domain | Model Type |
|---|---|---|
| Synthetic Regression | 1D | MLP |
| Simple ODE (Antiderivative) | 1D | DeepONet |
| Darcy Flow | 2D | DeepONet |
| Heat Equation | 2D + time | DeepONet |
| Burgers' Equation | 1D + time | DeepONet |
| Simple ODE using SPL | 1D | DeepONet |

## Project Structure

```
Curriculum_Learning/
├── src/
│   └── MFCL/                        # Core package
│       ├── __init__.py               # Public API exports
│       ├── config.py                 # Pydantic config models
│       ├── curriculum.py             # Curriculum orchestration, schedulers and
│       │                             # DifficultyMeasurer
│       ├── data/                     # Data layer: new API + legacy facades
│       │   ├── __init__.py           # Package exports; registers the datasets
│       │   ├── base.py               # Dataset ABC, DataError, train/test split,
│       │   │                         # DATA_ROOT
│       │   ├── registry.py           # register_dataset / create_dataset /
│       │   │                         # available_datasets
│       │   ├── legacy.py             # Backward-compatible facades (get_data,
│       │   │                         # generate_data, get_data_Heat, ...)
│       │   └── datasets/             # Built-in datasets (registered on import)
│       │       ├── __init__.py
│       │       ├── synthetic.py      # synthetic_regression
│       │       ├── ode.py            # simple_ode, simple_ode_spl
│       │       ├── darcy.py          # darcy
│       │       ├── heat.py           # heat
│       │       ├── burgers.py        # burgers
│       │       └── fracture.py       # hydraulic_fracture
│       ├── model.py                  # MLP, DeepONet_MLP and MIONET architectures
│       ├── trainer.py                # Training loop with curriculum learning
│       ├── trainStep.py              # Gradient steps (predefined + SPL)
│       └── utils.py                  # Plotting and data utilities
├── tests/                            # Unit tests
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_curriculum.py
│   ├── test_data.py                  # Legacy facade API
│   ├── test_dataset_base.py          # Dataset ABC and registry contract
│   ├── test_datasets.py              # Built-in dataset classes
│   ├── test_imports.py
│   ├── test_models.py
│   ├── test_train.py                 # End-to-end training (OS, Baby Step, SPL)
│   └── test_train_step.py
├── examples/                         # Jupyter notebooks per validated problem
├── .gitignore/                       # Git ignore file
├── pyproject.toml                    # Package metadata and dependencies
├── requirements.txt
├── README.md
├── LICENSE
└── CHANGELOG.md                      # Release history
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the full release history.

## License

Distributed under the MIT License. See `LICENSE` for more information.

## Future Work

- Full validation of SPL on all predefined CL problems
- Application to physics-informed neural networks (PINNs) and physics-informed neural operators (PINOs)

---
## Author

[Luis Felipe dos Santos Ribeiro](mailto:luissantos@tecgraf.puc-rio.br)