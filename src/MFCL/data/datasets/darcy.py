"""Steady 2-D Darcy flow dataset."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..base import DATA_ROOT, DataError, Dataset
from ..registry import register_dataset

_DARCY_DIR = DATA_ROOT / "data_darcy_ss_tx"
_K_FILE = _DARCY_DIR / "k_fields_3_100_001_005_01.npz"
_U_FILE = _DARCY_DIR / "u_solutions_3_100_001_005_01.npz"

#: level -> (permeability key, solution key).  Level 1 is the mildest
#: permeability contrast, level 3 the most severe.
_DARCY_KEYS = {
    1: ("ks_01", "usol_01"),
    2: ("ks_005", "usol_ks_005"),
    3: ("ks_001", "usol_001"),
}


@register_dataset("darcy")
class Darcy(Dataset):
    """Steady Darcy flow: ``-∇·(k(x)∇p) = f`` on a 512-node grid."""

    def get_data_problem(self, level, num_samples: int, test: bool):
        k_key, u_key = self._keys(level)
        if not _K_FILE.exists() or not _U_FILE.exists():
            raise DataError(
                f"Missing Darcy files under {_DARCY_DIR}. The `data/` "
                f"folder is not versioned — see the repository README.")

        k_fields = np.load(_K_FILE)
        u_fields = np.load(_U_FILE)
        x_grid = k_fields["x"].reshape(-1, 1)
        k_data = k_fields[k_key]
        u_data = u_fields[u_key]

        train_idx, test_idx = self.train_test_indices(
            n_total=k_data.shape[0], num_train=num_samples)
        idx = test_idx if test else train_idx

        branch = jnp.array(k_data[idx])
        trunk = jnp.array(x_grid)
        y = jnp.array(u_data[idx])
        return (branch, trunk), y

    @staticmethod
    def _keys(level):
        try:
            return _DARCY_KEYS[level]
        except KeyError:
            raise DataError(
                f"darcy expects levels {sorted(_DARCY_KEYS)}; got "
                f"{level!r}.") from None
