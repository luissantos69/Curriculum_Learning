"""
Legacy module-level loaders.

Every function here is a thin facade over the :class:`MFCL.data.Dataset`
classes registered in :mod:`MFCL.data.datasets`.  Signatures and argument
semantics are preserved so existing scripts, notebooks and the training
pipeline keep working unchanged; new code should use ``create_dataset`` or
the classes directly.

Behaviour differences with v1.0.0 (see ``docs/MANUAL.md``):

* train/test partitions are now **disjoint** (previously some loaders
  reused the same sample indices for both, or applied ``~`` to integer
  indices);
* ``get_data_ODE_spl`` returns the usual ``((branch, trunk), y)`` tuple
  instead of an empty tuple;
* the ``Heat`` loader subsamples only the spatial axes, so branch inputs
  and outputs stay aligned sample by sample.
"""

from __future__ import annotations

from typing import Any

from .base import DATA_ROOT, Dataset
from .registry import get_dataset_class

#: Directory holding the processed datasets (``<repo>/data/processed``).
PWD = DATA_ROOT

# level -> position in the ``num_samples`` list, mirroring the historical
# if/elif chains of ``get_data_burgers`` (ordinal level or grid value).
_BURGERS_ORDINAL = {
    1: 0, 16: 0,
    2: 1, 32: 1,
    3: 2, 64: 2,
    4: 3, 128: 3,
    5: 4, 256: 4,
    6: 5, 512: 5,
    7: 6, 1024: 6,
}

_FACADE_CACHE: dict[tuple, Dataset] = {}


def clear_facade_cache() -> None:
    """Drop every dataset instance created by the legacy facades."""
    _FACADE_CACHE.clear()


def _samples_index(num_samples: Any, level: Any, *, style: str = "value") -> int:
    """
    Resolve the legacy ``num_samples`` argument to a plain ``int``.

    Args:
        num_samples: an ``int`` (applies to every level) or the per-level
            list used by the configuration files.
        level: difficulty level being requested.
        style: ``"value"`` indexes the list by ``level - 1`` (so ``level``
            ``0`` picks the last entry); ``"burgers"`` uses the historical
            ordinal mapping.
    """
    if isinstance(num_samples, (int, float)) and not isinstance(
            num_samples, bool):
        return int(num_samples)
    samples = list(num_samples)
    if not samples:
        raise ValueError("`num_samples` must not be an empty sequence.")
    if style == "burgers":
        ordinal = _BURGERS_ORDINAL.get(level)
        if ordinal is None:
            raise ValueError(
                f"Unknown burgers level {level!r}. Expected one of "
                f"{sorted(_BURGERS_ORDINAL)}.")
        return int(samples[ordinal])
    return int(samples[level - 1])


def _dataset(name: str, level: Any, options: dict[str, Any]) -> Dataset:
    """Instantiate (and memoise) the dataset registered under ``name``."""
    cls = get_dataset_class(name)
    options = dict(options)
    try:
        key = (name, level, tuple(sorted(options.items())))
        hash(key)
    except TypeError:  # unhashable option (e.g. pre-loaded arrays)
        return cls(noise_levels=[level], num_samples=[1], **options)
    dataset = _FACADE_CACHE.get(key)
    if dataset is None:
        dataset = cls(noise_levels=[level], num_samples=[1], **options)
        _FACADE_CACHE[key] = dataset
    return dataset


def get_data(name: str, noise_level: Any, num_samples: Any = 1000,
             test: bool = False, core_data: Any = None, Gt: int = 64,
             **options: Any) -> tuple:
    """
    Load data by dataset name (general entry point).

    Args:
        name: registered dataset name (``config.dataset.type``).
        noise_level: difficulty level to load.
        num_samples: ``int`` or the per-level list from the configuration.
        test: whether to return the test partition.
        core_data: pre-loaded ``(alpha, solutions)`` pair for ``heat``.
        Gt: working grid for ``burgers``.
        **options: extra loader options, e.g. ``threshold`` for
            ``hydraulic_fracture``.

    Returns:
        ``((x_branch, x_trunk), y)``.
    """
    opts = dict(options)
    if name == "burgers":
        opts.setdefault("Gt", Gt)
    elif name == "heat" and core_data is not None:
        opts.setdefault("core_data", core_data)
    elif name == "hydraulic_fracture":
        opts.setdefault("threshold", 10.0)

    style = "burgers" if name == "burgers" else "value"
    n = _samples_index(num_samples, noise_level, style=style)
    dataset = _dataset(name, noise_level, opts)
    return dataset.get_data(noise_level, num_samples=n, test=test)


def generate_data(noise_level: Any, num_samples: Any = 1000) -> tuple:
    """
    Generate synthetic regression data.

    Args:
        noise_level: noise level (0 = noise-free, 1 = 0.1, 2 = 0.01,
            3 = 0.001).
        num_samples: ``int`` or the per-level list from the configuration.

    Returns:
        ``(x, y)``.
    """
    n = _samples_index(num_samples, noise_level)
    dataset = _dataset("synthetic_regression", noise_level, {})
    (x, _trunk), y = dataset.get_data(noise_level, num_samples=n)
    return x, y


def get_data_ODE(level: Any, num_samples: Any = 1000,
                 test: bool = False) -> tuple:
    """
    Load data for the simple ODE (antiderivative) problem.

    Returns:
        ``((s, x), u)`` — inputs ``(branch, trunk)`` and outputs ``u``.
    """
    n = _samples_index(num_samples, level)
    dataset = _dataset("simple_ode", level, {})
    return dataset.get_data(level, num_samples=n, test=test)


def get_data_ODE_spl(level: Any, num_samples: Any = 1000,
                     test: bool = False) -> tuple:
    """
    Load the pre-split antiderivative dataset.

    Train and test samples come from dedicated files, so ``num_samples``
    only truncates the requested partition.

    Returns:
        ``((s, x), u)`` (previously this function returned an empty tuple).
    """
    n = _samples_index(num_samples, level)
    dataset = _dataset("simple_ode_spl", level, {})
    return dataset.get_data(level, num_samples=n, test=test)


def get_test_data(noise_level: Any, num_samples: Any) -> dict:
    """
    Test partition of the simple ODE problem as a dict.

    Returns:
        ``{'x': (s, x_trunk), 'y': u}``.
    """
    (branch, trunk), y = get_data_ODE(noise_level, num_samples, test=True)
    return {"x": (branch, trunk), "y": y}


def get_data_Darcy(level: Any, num_samples: Any = 1000,
                   test: bool = False) -> tuple:
    """
    Load data for the 2-D steady Darcy flow problem.

    Returns:
        ``((s, x), P)`` — inputs ``(branch, trunk)`` and pressure ``P``.
    """
    n = _samples_index(num_samples, level)
    dataset = _dataset("darcy", level, {})
    return dataset.get_data(level, num_samples=n, test=test)


def get_data_Heat(level: Any, num_samples: Any = 1000, test: bool = False,
                  core_data: Any = None) -> tuple:
    """
    Load data for the 2-D space + time heat equation.

    Args:
        level: difficulty level (1..4, smaller grid = harder).
        num_samples: ``int`` or the per-level list from the configuration.
        test: whether to return the test partition.
        core_data: optional pre-loaded ``(alpha, solutions)`` pair to avoid
            re-reading the solution file from disk.

    Returns:
        ``((s, x), T)`` — inputs ``(branch, trunk)`` and temperature ``T``.
    """
    opts = {"core_data": core_data} if core_data is not None else {}
    n = _samples_index(num_samples, level)
    dataset = _dataset("heat", level, opts)
    return dataset.get_data(level, num_samples=n, test=test)


def get_data_burgers(level: Any, num_samples: Any = 1000, test: bool = False,
                     Gt: int = 64) -> tuple:
    """
    Load data for the 1-D space + time Burgers problem.

    Args:
        level: difficulty level (1..7, or the grid value 16..1024).
        num_samples: ``int`` or the per-level list from the configuration.
        test: whether to return the test partition.
        Gt: working grid resolution (must be <= the level grid).

    Returns:
        ``((s, x), u)`` — inputs ``(branch, trunk)`` and solution ``u``.
    """
    n = _samples_index(num_samples, level, style="burgers")
    dataset = _dataset("burgers", level, {"Gt": Gt})
    return dataset.get_data(level, num_samples=n, test=test)


def get_data_hydraulic_fracture(level: Any, num_samples: Any = 200,
                                test: bool = False, threshold: float = 10.0,
                                Gt: int = 64) -> tuple:
    """
    Load data for the hydraulic fracturing problem.

    Args:
        level: difficulty level (1/32 = 296 samples, 2/16 = 149 samples).
        num_samples: ``int`` or the per-level list from the configuration.
        test: whether to return the test partition.
        threshold: trunk coordinate cut-off and normalisation scale.
        Gt: unused, kept for signature compatibility.

    Returns:
        ``((s, x), u)`` — inputs ``(branch, trunk)`` and opening field ``u``.
    """
    del Gt  # signature compatibility only
    opts = {"threshold": threshold}
    n = _samples_index(num_samples, level)
    dataset = _dataset("hydraulic_fracture", level, opts)
    return dataset.get_data(level, num_samples=n, test=test)
