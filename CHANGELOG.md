# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-08-05

First official release of **MFCL — Multifidelity Curriculum Learning**.

### Added

- Core package `MFCL` (src layout) with modules for configuration, data
  loading, models, curriculum orchestration, training and gradient steps.
- Typed configuration via Pydantic (`config.py`).
- Predefined curriculum learning strategies: **One Pass** and **Baby Step**.
- **Self-Paced Learning (SPL)** as an MVP (`ts_type: "SPL"`).
- Expertise schedules: `linear`, `discrete` and `exponential`.
- Model architectures: `MLP` and `DeepONet_MLP` (Flax Linen).
- Data loaders for: synthetic regression, simple ODE (antiderivative),
  2D Darcy flow, 2D+time heat equation and 1D+time Burgers' equation.
- Unit test suite covering the core pipeline modules.
- Example notebooks for the validated problems.

### Changed

- Refactored the training step into a unified implementation
  (`train_step_unified.py`).
- Replaced hard-coded absolute paths with dynamic `pathlib`-based paths.
- Standardized type hints and docstrings to English across the package.

### Fixed

- Baby-step input format for curriculum sampling.
- Exponential scheduler bounded to the range `[0, n_levels]`.
- Removed stale `run.py` imports pointing to deleted modules.
- `.gitignore` entries to support editable installs (`pip install -e .`).

[1.0.0]: https://github.com/luissantos69/Curriculum_Learning/releases/tag/v1.0.0
