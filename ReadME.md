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

## Quick Start

```bash
pip install -r requirements.txt
python src/_run.py
```

## Project Structure

```
Curriculum_Learning/
├── src/               # Core framework modules
├── experiments/       # Experiment scripts
├── configs/           # YAML configuration files
├── tests/             # Unit tests
├── notebooks/         # Jupyter notebooks for analysis
├── data/              # Generated/processed/raw data
└── results/           # Training outputs and plots
```

## Author

[Luis Felipe dos Santos Ribeiro](mailto:luissantos@tecgraf.puc-rio.br)