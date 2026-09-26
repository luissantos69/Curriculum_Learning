# API Reference

Complete public API of MFCL. All symbols are importable from the package root unless noted.

```python
from MFCL import (
    get_config, get_data,
    Curriculum, TrainingSchedule, DifficultyMeasurer,
    MLP, DeepONet_MLP,
    train,
)
from MFCL.model import MIONET
from MFCL.utils import plot_loss, reg_plot, plot_preds_residuals, plot_expectogram
```

---

## Package Root

::: MFCL
    options:
      show_root_heading: true
      heading_level: 2

---

## Modules

- [config](config.md) — Pydantic configuration models & `get_config()`
- [data](data.md) — Data layer: registry, base class, legacy facades, built-in datasets
- [model](model.md) — MLP, DeepONet_MLP, MIONET architectures
- [curriculum](curriculum.md) — Curriculum, TrainingSchedule, DifficultyMeasurer
- [trainer](trainer.md) — Training loop, StateInitializer, BatchSampler, MetricsLogger
- [train_step](train_step.md) — Gradient steps (predefined + SPL)
- [utils](utils.md) — Plotting helpers & heat core-data loader