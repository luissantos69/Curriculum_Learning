# `MFCL.data` — Data Layer

The data layer is now a package with a registry-based architecture.

## Package Overview

::: MFCL.data
    options:
      show_root_heading: true
      heading_level: 2

---

## Submodules

### `MFCL.data.base` — Abstract Base Class

::: MFCL.data.base
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - DataError
        - Dataset

### `MFCL.data.registry` — Dataset Registry

::: MFCL.data.registry
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - register_dataset
        - available_datasets
        - get_dataset_class
        - create_dataset

### `MFCL.data.legacy` — Backward-Compatible Facades

Legacy loaders kept for compatibility with older notebooks/experiments.

::: MFCL.data.legacy
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - clear_facade_cache
        - get_data
        - generate_data
        - get_data_ODE
        - get_test_data
        - get_data_ODE_spl
        - get_data_Darcy
        - get_data_Heat
        - get_data_burgers
        - get_data_hydraulic_fracture

### Built-in Datasets (`MFCL.data.datasets`)

Each dataset is a class registered on import. Access via `create_dataset(config)` or the legacy facades.

| Dataset | Key | Domain | Description |
|---------|-----|--------|-------------|
| Synthetic Regression | `synthetic_regression` | 1D | `sin(x)` with configurable noise |
| Simple ODE | `simple_ode` | 1D | Antiderivative problem |
| Burgers' Equation | `burgers` | 1D + time | Viscous Burgers |
| Simple ODE SPL | `simple_ode_spl` | 1D | SPL-ready variant |

Individual dataset modules (auto-registered):

::: MFCL.data.datasets.synthetic
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - SyntheticRegressionDataset

::: MFCL.data.datasets.ode
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - SimpleODEDataset
        - SimpleODESPLDataset

::: MFCL.data.datasets.burgers
    options:
      show_root_heading: true
      heading_level: 4
      members:
        - BurgersDataset