"""2-D space + time heat equation dataset."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..base import DATA_ROOT, DataError, Dataset
from ..registry import register_dataset

_HEAT_DIR = DATA_ROOT / "heat_MF_data"
_ALPHA_FILE = _HEAT_DIR / "2D_heat_eq_alpha_Dirichlet.npy"
_SOLUTION_FILE = _HEAT_DIR / "2D_heat_eq_sol_Dirichlet.npy"

#: level -> spatial sub-sampling stride.  Level 4 is the full grid.
_STRIDE = {1: 10, 2: 5, 3: 2, 4: 1}


@register_dataset("heat")
class Heat(Dataset):
    """
    Heat equation with Dirichlet boundary conditions.

    File layouts (see ``data/processed/heat_MF_data/process_data.ipynb``):

    * ``2D_heat_eq_alpha_Dirichlet.npy`` — shape ``(n_f,)``, one diffusivity
      per sample (200 samples);
    * ``2D_heat_eq_sol_Dirichlet.npy`` — shape ``(nt, nx, ny, n_f)``.

    Levels reduce the **spatial** resolution only:

    ====  ===========================
    level stride (``nx`` and ``ny``)
    ====  ===========================
    1     10 (100×100 → 10×10)
    2     5
    3     2
    4     1 (full grid)
    ====  ===========================

    ``nt`` (100 time steps) and the sample axis are always kept intact, so
    branch inputs and outputs stay aligned sample by sample.

    Options:
        ``core_data``: pre-loaded ``(alpha, solutions)`` pair, used to avoid
        re-reading the ~1.6 GB solution file (``DifficultyMeasurer`` passes
        this automatically).
    """

    def get_data_problem(self, level, num_samples: int, test: bool):
        stride = self._stride(level)
        alpha, solutions = self._core_data()

        # (nt, nx, ny, n_f) -> stride on the spatial axes only
        u = solutions[:, ::stride, ::stride, :]
        # (n_f, nt, nx', ny')
        u = jnp.moveaxis(jnp.asarray(u), -1, 0)

        branch_grid = alpha.reshape(-1, 1)
        n_total = branch_grid.shape[0]

        train_idx, test_idx = self.train_test_indices(
            n_total=n_total, num_train=num_samples)
        idx = test_idx if test else train_idx

        t_axis = np.linspace(0.0, 1.0, u.shape[1])
        x_axis = np.linspace(0.0, 1.0, u.shape[2])
        y_axis = np.linspace(0.0, 1.0, u.shape[3])
        tt, xx, yy = np.meshgrid(t_axis, x_axis, y_axis)
        trunk = jnp.stack(
            [tt.flatten(), xx.flatten(), yy.flatten()], axis=-1)

        branch = jnp.array(branch_grid[idx])
        y = jnp.array(u[idx]).reshape(len(idx), -1)
        return (branch, trunk), y

    def _core_data(self):
        cached = self.options.get("core_data")
        if cached is not None:
            return cached
        if not _ALPHA_FILE.exists() or not _SOLUTION_FILE.exists():
            raise DataError(
                f"Missing heat files under {_HEAT_DIR}. The `data/` folder "
                f"is not versioned — see the repository README.")
        alpha = np.load(_ALPHA_FILE)
        solutions = np.load(_SOLUTION_FILE, mmap_mode="r")
        return alpha, solutions

    @staticmethod
    def _stride(level) -> int:
        try:
            return _STRIDE[level]
        except KeyError:
            raise DataError(
                f"heat expects levels {sorted(_STRIDE)}; got {level!r}."
            ) from None
