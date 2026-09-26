"""Abstract base class for MFCL datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np

#: Root of the processed datasets (``<repo>/data/processed``).
DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "processed"


class DataError(ValueError):
    """Raised when a dataset cannot be built or violates the data contract."""


class Dataset(ABC):
    """
    Base class for every dataset consumed by MFCL.

    A subclass only has to implement :meth:`get_data_problem` and return the
    tuple ``((x_branch, x_trunk), y)``.  Level bookkeeping, per-level sample
    counts, caching and contract validation are handled by :meth:`get_data`,
    which is the method used by the training pipeline.

    Parameters
    ----------
    noise_levels:
        Ordered list of difficulty levels exposed to the curriculum.
        The list position is the *expertise index*; the value is forwarded
        to :meth:`get_data_problem` untouched.
    num_samples:
        Samples requested per level.  A single ``int`` is broadcast to every
        level; a sequence must have exactly ``len(noise_levels)`` entries.
    **options:
        Loader-specific options (e.g. ``Gt`` for Burgers, ``threshold`` for
        hydraulic fracture), normally forwarded from ``config.dataset.options``.

    Notes
    -----
    Instances cache every ``(level, num_samples, test)`` request, so loading
    the same level twice is free.  Use :meth:`clear_cache` to drop the cache
    (e.g. in long-running processes that reload from disk).
    """

    def __init__(self,
                 noise_levels: Sequence[Any],
                 num_samples: int | Sequence[int],
                 **options: Any) -> None:
        if noise_levels is None or len(noise_levels) == 0:
            raise DataError("`noise_levels` must contain at least one level.")
        self.noise_levels: list[Any] = list(noise_levels)
        self.num_samples: list[int] = self._align_samples(num_samples)
        self.options: dict[str, Any] = dict(options)
        self._cache: dict[tuple, tuple] = {}

    # ------------------------------------------------------------------ #
    # Public API — do not override                                       #
    # ------------------------------------------------------------------ #
    def get_data(self, level: Any, *, num_samples: int | None = None,
                 test: bool = False) -> tuple:
        """
        Return ``((x_branch, x_trunk), y)`` for one difficulty level.

        This is the single entry point used by the framework.  It resolves
        ``level`` to its position in ``noise_levels``, picks the per-level
        ``num_samples``, delegates to :meth:`get_data_problem`, validates the
        returned tuple against the data contract and caches the result.

        Args:
            level: value stored in ``noise_levels`` for the wanted level.
            num_samples: override the configured pool size for this request.
            test: whether the *test* partition is requested.

        Returns:
            The tuple ``((x_branch, x_trunk), y)``.

        Raises:
            DataError: unknown level, or a malformed tuple/shape returned by
                :meth:`get_data_problem`.
        """
        idx = self._index_of(level)
        n = self.num_samples[idx] if num_samples is None else int(num_samples)
        key = (level, n, bool(test))
        if key not in self._cache:
            raw = self.get_data_problem(level, n, bool(test))
            self._cache[key] = self._validate(raw, level=level, test=bool(test))
        return self._cache[key]

    def get_all_levels(self) -> dict[Any, dict[str, Any]]:
        """
        Load every level and return ``{level: {"x":…, "xt":…, "y":…}}``.

        This is the shape consumed by ``DifficultyMeasurer``.
        """
        return {level: self.as_dict(self.get_data(level))
                for level in self.noise_levels}

    def get_test_data(self) -> tuple:
        """Return the test partition of the last (hardest) level."""
        return self.get_data(self.noise_levels[-1], test=True)

    def clear_cache(self) -> None:
        """Drop every cached request."""
        self._cache.clear()

    @property
    def num_levels(self) -> int:
        return len(self.noise_levels)

    # ------------------------------------------------------------------ #
    # Hooks — shared helpers subclasses may reuse or override            #
    # ------------------------------------------------------------------ #
    @staticmethod
    def as_dict(data: tuple) -> dict[str, Any]:
        """Convert ``((x_branch, x_trunk), y)`` into a plain dict."""
        (x, xt), y = data
        return {"x": x, "xt": xt, "y": y}

    @staticmethod
    def train_test_indices(n_total: int, num_train: int,
                           seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
        """
        Deterministic, disjoint train/test split.

        No sample appears in both partitions.  ``num_train`` is clamped to
        ``[1, n_total - 1]`` so both partitions are non-empty.

        Returns:
            ``(train_idx, test_idx)`` as sorted integer arrays.
        """
        n_total = int(n_total)
        num_train = int(num_train)
        if n_total < 2:
            raise DataError(
                f"Cannot split {n_total} sample(s): need at least 2.")
        if num_train < 1:
            raise DataError(
                f"`num_train` must be >= 1, got {num_train}.")
        num_train = min(num_train, n_total - 1)
        permutation = np.random.default_rng(seed).permutation(n_total)
        train_idx = np.sort(permutation[:num_train])
        test_idx = np.sort(permutation[num_train:])
        return train_idx, test_idx

    def _index_of(self, level: Any) -> int:
        try:
            return self.noise_levels.index(level)
        except ValueError:
            raise DataError(
                f"Unknown level {level!r} for dataset "
                f"{type(self).__name__}. Available levels: "
                f"{self.noise_levels}.") from None

    def _align_samples(self, num_samples: int | Sequence[int]) -> list[int]:
        n_levels = len(self.noise_levels)
        if isinstance(num_samples, (int, np.integer)):
            return n_levels * [int(num_samples)]
        samples = list(num_samples)
        if len(samples) != n_levels:
            raise DataError(
                f"`num_samples` has {len(samples)} entries but "
                f"`noise_levels` has {n_levels} levels: {self.noise_levels}.")
        return [int(value) for value in samples]

    def _validate(self, out: Any, *, level: Any, test: bool) -> tuple:
        """Check the data contract and return the tuple untouched."""
        where = f"(level={level!r}, test={test})"
        type_name = type(self).__name__

        if not isinstance(out, tuple) or len(out) != 2:
            raise DataError(
                f"{type_name}.get_data_problem must return "
                f"((x_branch, x_trunk), y); got {type(out).__name__} {where}.")

        inputs, y = out
        if not isinstance(inputs, tuple) or len(inputs) != 2:
            raise DataError(
                f"{type_name}.get_data_problem must return a "
                f"(x_branch, x_trunk) pair as the first element; got "
                f"{type(inputs).__name__} {where}.")

        x_branch, _x_trunk = inputs
        x_shape = np.shape(x_branch)
        y_shape = np.shape(y)

        if len(x_shape) != 2:
            raise DataError(
                f"{type_name}: x_branch must be 2-D (n_samples, n_features), "
                f"got shape {x_shape} {where}.")
        if x_shape[0] == 0:
            raise DataError(
                f"{type_name}: x_branch has 0 samples {where}.")
        if len(y_shape) not in (1, 2):
            raise DataError(
                f"{type_name}: y must be 1-D or 2-D, got shape {y_shape} "
                f"{where}.")
        if y_shape[0] != x_shape[0]:
            raise DataError(
                f"{type_name}: y has {y_shape[0]} samples but x_branch has "
                f"{x_shape[0]} {where}.")
        if y_shape[0] == 0:
            raise DataError(f"{type_name}: y has 0 samples {where}.")

        return out

    # ------------------------------------------------------------------ #
    # To be implemented by the user                                      #
    # ------------------------------------------------------------------ #
    @abstractmethod
    def get_data_problem(self, level: Any, num_samples: int,
                         test: bool) -> tuple:
        """
        Load and return ``((x_branch, x_trunk), y)`` for a single level.

        This is the only method a user must implement.

        Args:
            level: difficulty level value taken from ``noise_levels``.
            num_samples: number of samples requested for this level.
            test: ``True`` when the test partition is requested.

        Returns:
            ``((x_branch, x_trunk), y)`` where ``x_branch`` is 2-D with one
            row per sample, ``x_trunk`` holds the query coordinates (or a
            placeholder for non-operator models) and ``y`` has one row per
            sample.
        """
        raise NotImplementedError
