"""Antiderivative (simple ODE) operator-learning datasets."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..base import DATA_ROOT, DataError, Dataset
from ..registry import register_dataset

_ODE_DIR = DATA_ROOT / "mf_data_ode_new"

#: difficulty level -> file with the GRF input functions and their integrals.
_ODE_FILES = {
    1: "New_GRF_Euler_lf_0_1_Npts_5.npz",
    2: "New_GRF_Euler_lf_0_1_Npts_10.npz",
    3: "New_GRF_Euler_lf_0_1_Npts_50.npz",
    4: "New_GRF_Euler_lf_0_1_Npts_100.npz",
}


@register_dataset("simple_ode")
class SimpleODE(Dataset):
    """
    Antiderivative problem: learn ``u(x) = ∫₀ˣ f(s) ds`` from GRF samples.

    Levels select the fidelity of the stored discretisation:

    ====  ==========================================
    level file
    ====  ==========================================
    1     ``New_GRF_Euler_lf_0_1_Npts_5.npz``
    2     ``New_GRF_Euler_lf_0_1_Npts_10.npz``
    3     ``New_GRF_Euler_lf_0_1_Npts_50.npz``
    4     ``New_GRF_Euler_lf_0_1_Npts_100.npz``
    ====  ==========================================

    The split is positional and disjoint: training takes the first
    ``num_samples`` functions and testing takes the remainder of the same
    file (1000 functions in total).
    """

    def get_data_problem(self, level, num_samples: int, test: bool):
        path = _ODE_DIR / self._file(level)
        if not path.exists():
            raise DataError(
                f"Missing dataset file: {path}. The `data/` folder is not "
                f"versioned — see the repository README.")
        with np.load(path) as data:
            x_points = data["X_points"].reshape(-1, 1)
            solutions = data["U_sol"]
            functions = data["S_samples"]

        if test:
            functions = functions[num_samples:]
            solutions = solutions[num_samples:]
        else:
            functions = functions[:num_samples]
            solutions = solutions[:num_samples]

        return (jnp.array(functions), jnp.array(x_points)), jnp.array(solutions)

    @staticmethod
    def _file(level) -> str:
        try:
            return _ODE_FILES[level]
        except KeyError:
            raise DataError(
                f"simple_ode expects levels {sorted(_ODE_FILES)}; "
                f"got {level!r}.") from None


@register_dataset("simple_ode_spl")
class SimpleODESPL(Dataset):
    """
    Antiderivative dataset already split into SPL train/test files.

    Unlike :class:`SimpleODE`, both partitions come from dedicated files
    (``..._SPL_train.npz`` with 1600 functions and ``..._SPL_test.npz`` with
    2400 functions), so the split is fixed by construction.

    The level value is a label only — every level reads the same pair of
    files — so a single-element ``noise_levels`` (e.g. ``[1]``) is the
    natural configuration.
    """

    TRAIN_FILE = _ODE_DIR / "New_GRF_Euler_lf_0_1_Npts_100_SPL_train.npz"
    TEST_FILE = _ODE_DIR / "New_GRF_Euler_lf_0_1_Npts_100_SPL_test.npz"

    def get_data_problem(self, level, num_samples: int, test: bool):
        path = self.TEST_FILE if test else self.TRAIN_FILE
        if not path.exists():
            raise DataError(
                f"Missing dataset file: {path}. The `data/` folder is not "
                f"versioned — see the repository README.")
        with np.load(path) as data:
            functions = data["S_samples"][:num_samples]
            x_points = data["X_points"].reshape(-1, 1)
            solutions = data["U_sol"][:num_samples]

        return (jnp.array(functions), jnp.array(x_points)), jnp.array(solutions)
