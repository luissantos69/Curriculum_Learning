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

[1.0.0]: https://github.com/luissantos69/Curriculum_Learning/releases/tag/v1.0.0

## [1.1.0] - 2026-09-25

Multi-input operator network (MIONET), hydraulic-fracture dataset and a
refactored full-batch SPL training flow with configurable pacing.

### Added

- New `MIONET` architecture (Flax Linen): multiple branch networks whose
  outputs are fused by element-wise product and combined with a trunk
  network (`src/MFCL/model.py`).
- New `hydraulic_fracture` dataset loader (`get_data_hydraulic_fracture`),
  registered in `get_data`: two fidelity levels (296/150 samples), removal
  of known bad samples, optional spatial thresholding, coordinate
  normalization and train/test split.
- `curriculum.is_mionet` flag and a dedicated MIONet state initializer.
- Configurable data normalization via `training.scaler`
  (`minmax_0_1`, `minmax_1_1`, `standard`, `none`).
- Configurable SPL pacing scheme via `curriculum.params.pacing`
  (`hard` or `soft-linear`).
- JIT-compiled test evaluation inside the training loop.

### Changed

- SPL now trains on the **full batch** with data pre-normalized once,
  outside the training loop, instead of mini-batches with per-sample loss
  memory.
- `SPL_train_step` returns 5 values `(params, state, loss, v_star, lambda_t)`
  (previously 8); `batch_idx` and `loss_memory` arguments removed.
- Training now returns the **best-validation state** instead of the final
  state; `v_memory` and `loss_memory` removed from the metrics dictionary.
- Dynamic learning-rate decay now uses `optax.adamaxw` instead of
  `optax.adamw`.
- `DifficultyMeasurer` reads the scaler from configuration instead of a
  fixed class attribute; unknown scalers return raw data instead of raising.
- SPL logging now reports lambda, losses and the selected-sample ratio.
- Unit tests updated for the new SPL signature.

### Removed

- `loss_fn_spl` and `get_vstar` from `MFCL.trainStep`, superseded by the
  full-batch SPL step.

[1.1.0]: https://github.com/luissantos69/Curriculum_Learning/compare/v1.0.0...v1.1.0

