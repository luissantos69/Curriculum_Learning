"""Synthetic 1-D regression problem (MLP baseline)."""

from __future__ import annotations

import jax.numpy as jnp
from jax import random

from ..base import DataError, Dataset
from ..registry import register_dataset


@register_dataset("synthetic_regression")
class SyntheticRegression(Dataset):
    """
    ``y = sin(2πx) + σ·ε`` with ``x ~ U(-1, 1)``.

    Noise σ is fixed per **integer** level:

    ==================  =========
    level               σ
    ==================  =========
    ``0``               0.0 (noise-free)
    ``1``               0.1
    ``2``               0.01
    ``3``               0.001
    ==================  =========

    Level ``1`` is therefore the *hardest* (noisiest) level and level ``3``
    the easiest — the reverse of the PDE datasets.  The same PRNG key
    ``int(42 * level)`` is used for inputs and noise, so results are
    reproducible across runs.

    The trunk is a scalar placeholder (``0.0``); this dataset targets
    ``is_don: false`` (MLP) models.
    """

    NOISE_BY_LEVEL = {0: 0.0, 1: 0.1, 2: 0.01, 3: 0.001}

    def get_data_problem(self, level, num_samples: int, test: bool):
        sigma = self._sigma(level)
        key = random.PRNGKey(int(42 * level))
        x = random.uniform(key, shape=(num_samples, 1),
                           minval=-1.0, maxval=1.0)
        noise = sigma * random.normal(key, shape=(num_samples, 1))
        y = jnp.sin(2 * jnp.pi * x) + noise
        return (x, 0.0), y

    @classmethod
    def _sigma(cls, level) -> float:
        if int(level) != level or int(level) not in cls.NOISE_BY_LEVEL:
            raise DataError(
                f"synthetic_regression expects integer levels "
                f"{sorted(cls.NOISE_BY_LEVEL)} (σ per level); got {level!r}. "
                f"Note: level 1 is the noisiest, level 3 the cleanest.")
        return cls.NOISE_BY_LEVEL[int(level)]
