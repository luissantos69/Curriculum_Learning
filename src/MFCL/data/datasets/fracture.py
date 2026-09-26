"""Hydraulic fracturing (FEM surrogate) dataset."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..base import DATA_ROOT, DataError, Dataset
from ..registry import register_dataset

_HF_DIR = DATA_ROOT / "hydraulic_fracture"
_COORDS_FILE = _HF_DIR / "coords_HF.npy"

#: level -> files plus the corrupted samples dropped at load time.
_LEVELS = {
    1: {
        "perm": "PERM_296.npy",
        "flow": "FLOW_296.npy",
        "out": "PFOPEN_LF_296_interp_HF.npy",
        "remove": [0, 51, 101, 150],
    },
    32: {
        "perm": "PERM_296.npy",
        "flow": "FLOW_296.npy",
        "out": "PFOPEN_LF_296_interp_HF.npy",
        "remove": [0, 51, 101, 150],
    },
    2: {
        "perm": "PERM_150.npy",
        "flow": "FLOW_150.npy",
        "out": "PFOPEN_HF_150.npy",
        "remove": [0],
    },
    16: {
        "perm": "PERM_150.npy",
        "flow": "FLOW_150.npy",
        "out": "PFOPEN_HF_150.npy",
        "remove": [0],
    },
}


@register_dataset("hydraulic_fracture")
class HydraulicFracture(Dataset):
    """
    Hydraulic fracturing surrogate: predict the fracture opening field from
    (permeability, flow-rate) pairs.

    Levels select the sample set:

    ====  =======================================  =========
    level input files                              samples
    ====  =======================================  =========
    1/32  ``PERM_296`` + ``FLOW_296`` +            296
          ``PFOPEN_LF_296_interp_HF``
    2/16  ``PERM_150`` + ``FLOW_150`` +            149
          ``PFOPEN_HF_150``
    ====  =======================================  =========

    Corrupted rows are deleted at load time (4 rows for level 1, 1 row for
    level 2), so the level-2 set has 149 usable samples — training/test
    indices are drawn against that actual count.

    The output keeps only the last stored step and the trunk coordinates
    with ``x <= threshold``, then:

    * ``x / threshold`` (absolute coordinate → [0, 1]);
    * ``y`` min-max scaled to [0, 1].

    Options:
        ``threshold``: coordinate cut-off (default 10.0).  ``None`` disables
        the truncation.
    """

    def get_data_problem(self, level, num_samples: int, test: bool):
        spec = self._spec(level)
        threshold = self.options.get("threshold", 10.0)

        required = [spec["perm"], spec["flow"], spec["out"]]
        missing = [f for f in required
                   if not (_HF_DIR / f).exists() or not _COORDS_FILE.exists()]
        if missing:
            raise DataError(
                f"Missing hydraulic_fracture files {missing} under "
                f"{_HF_DIR}. The `data/` folder is not versioned — see the "
                f"repository README.")

        k_data = np.delete(np.load(_HF_DIR / spec["perm"]),
                           spec["remove"], axis=0)
        f_data = np.delete(np.load(_HF_DIR / spec["flow"]),
                           spec["remove"], axis=0)
        out_data = np.delete(np.load(_HF_DIR / spec["out"]),
                             spec["remove"], axis=0)
        # coordinates are shared by both levels; copy: they are normalised
        # in place below and the file array must stay pristine.
        coords = np.array(np.load(_COORDS_FILE), copy=True)

        if threshold is not None:
            keep = np.where(coords[:, 0] <= threshold)[0]
            coords = coords[keep]
            out_data = out_data[:, keep]
        # keep only the last stored step -> (n_samples, n_coords)
        out_data = out_data[..., -1]

        n_total = k_data.shape[0]
        train_idx, test_idx = self.train_test_indices(
            n_total=n_total, num_train=num_samples)
        idx = test_idx if test else train_idx

        if threshold is not None:
            coords[:, 0] = coords[:, 0] / threshold
        coord_range = coords[:, 1].max() - coords[:, 1].min()
        if coord_range > 0:
            coords[:, 1] = (coords[:, 1] - coords[:, 1].min()) / coord_range

        branch = np.concatenate([k_data[idx], f_data[idx]], axis=-1)
        trunk = jnp.array(coords)
        y = jnp.array(out_data[idx]).reshape(len(idx), -1)
        return (jnp.array(branch), trunk), y

    @staticmethod
    def _spec(level) -> dict:
        try:
            return _LEVELS[level]
        except KeyError:
            raise DataError(
                f"hydraulic_fracture expects levels {sorted(_LEVELS)}; "
                f"got {level!r}.") from None
