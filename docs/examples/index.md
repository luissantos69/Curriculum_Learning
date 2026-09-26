# Examples

Worked examples for each validated problem. Each page includes a minimal config, the model to use, and how to run it.

## Available Examples

| Problem | Domain | Model | Notebook | Data Required |
|---------|--------|-------|----------|---------------|
| [Synthetic Regression](synthetic_regression.md) | 1D | MLP | `examples/simpleMLP.ipynb` | ❌ Synthetic |
| [Simple ODE](simple_ode.md) | 1D | DeepONet | `examples/simple_ode.ipynb` | ✅ `data/processed/mf_data_ode_new/` |
| [Burgers' Equation](burgers.md) | 1D + time | DeepONet | `examples/burgers.ipynb` | ✅ `data/processed/mf_data_burgers/` |
| [Simple ODE SPL](simple_ode_spl.md) | 1D | DeepONet | `examples/simple_ode_spl.ipynb` | ✅ `data/processed/mf_data_ode_new/` |

> **Note:** Only 4 notebooks are tracked in git (`simpleMLP.ipynb`, `simple_ode.ipynb`, `simple_ode_spl.ipynb`, `burgers.ipynb`). The Darcy and Heat notebooks exist locally but are gitignored. All examples below work with the config snippets shown — notebooks are for exploration.

## Data Setup

External datasets are not in the repo. Expected layout:

```
data/processed/
├── mf_data_ode_new/       # simple_ode, simple_ode_spl
├── mf_data_burgers/       # burgers
└── mf_data_hf/            # hydraulic_fracture
```

See [Data Layer](../api/data.md) for dataset details and generators in `data/gen/`.