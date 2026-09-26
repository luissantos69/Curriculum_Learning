"""1-D space + time Burgers' equation dataset."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..base import DATA_ROOT, DataError, Dataset
from ..registry import register_dataset

_BURGERS_DIR = DATA_ROOT / "burgers_MF_data"
_INPUT_FILE = _BURGERS_DIR / "burgers_initial_conditions.npz"

#: level -> stored grid resolution (either the ordinal level or the grid
#: value itself is accepted as a level).
_GRID_BY_LEVEL = {1: 16, 2: 32, 3: 64, 4: 128, 5: 256, 6: 512, 7: 1024}
_SOLUTION_FILE = {grid: _BURGERS_DIR / f"burgers_solutions_nx{grid}.npz"
                  for grid in _GRID_BY_LEVEL.values()}

_TIME_STEPS = 10


@register_dataset("burgers")
class Burgers(Dataset):
    """
    Viscous Burgers' equation on ``x ∈ [0, 2π]`` with periodic boundary
    conditions.

    Levels select the stored solution grid:

    ====  ===============
    level grid resolution
    ====  ===============
    1/16  16
    2/32  32
    3/64  64
    4/128 128
    5/256 256
    6/512 512
    7/1024 1024
    ====  ===============

    The solution is decimated to the working grid ``Gt`` and the initial
    conditions to ``1024 / Gt`` points.  ``Gt`` must not exceed the level
    grid.  Trunk coordinates are the 10 time steps × ``Gt`` space points.

    Options:
        ``Gt``: working grid resolution (default 64).
    """

    def get_data_problem(self, level, num_samples: int, test: bool):
        grid = self._grid(level)
        work_grid = int(self.options.get("Gt", 64))
        if work_grid > grid:
            raise DataError(
                f"Gt must be <= the level grid. Got Gt={work_grid} > "
                f"level={grid}.")

        inputs_path = _INPUT_FILE
        solutions_path = _SOLUTION_FILE[grid]
        if not inputs_path.exists() or not solutions_path.exists():
            raise DataError(
                f"Missing Burgers files under {_BURGERS_DIR}. The `data/` "
                f"folder is not versioned — see the repository README.")

        with np.load(inputs_path) as inputs:
            u0 = inputs["u0"]                      # (n_total, 1024)
        with np.load(solutions_path) as solutions:
            u_vals = solutions["u_vals"]           # (n_total, 101, grid)

        space_factor = u_vals.shape[-1] // work_grid
        input_factor = u0.shape[-1] // work_grid

        train_idx, test_idx = self.train_test_indices(
            n_total=u_vals.shape[0], num_train=num_samples)
        idx = test_idx if test else train_idx

        x_axis = np.arange(0.0, 2 * np.pi, 2 * np.pi / work_grid)
        t_axis = np.linspace(0.0, 100.0, _TIME_STEPS)
        tt, xx = np.meshgrid(t_axis, x_axis, indexing="ij")
        trunk = jnp.stack([tt.flatten(), xx.flatten()], axis=-1)

        branch = jnp.array(u0[idx, ::input_factor])
        y = jnp.array(u_vals[idx, ::11, ::space_factor]).reshape(
            len(idx), -1)
        return (branch, trunk), y

    @staticmethod
    def _grid(level) -> int:
        if level in _SOLUTION_FILE:
            return int(level)
        try:
            return _GRID_BY_LEVEL[level]
        except KeyError:
            raise DataError(
                f"burgers expects levels {sorted(_GRID_BY_LEVEL)} or grid "
                f"values {sorted(_SOLUTION_FILE)}; got {level!r}."
            ) from None
