"""Registry mapping dataset names (``config.dataset.type``) to classes."""

from __future__ import annotations

from typing import Any, Callable

from .base import Dataset

_REGISTRY: dict[str, type[Dataset]] = {}


def register_dataset(name: str) -> Callable[[type[Dataset]], type[Dataset]]:
    """
    Class decorator that registers a :class:`Dataset` under ``name``.

    ``name`` is the value used in ``config.dataset.type``.

    Raises:
        ValueError: if ``name`` is empty or already registered.
        TypeError: if the decorated object is not a ``Dataset`` subclass.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Dataset name must be a non-empty string.")

    def decorator(cls: type[Dataset]) -> type[Dataset]:
        if not isinstance(cls, type) or not issubclass(cls, Dataset):
            raise TypeError(
                f"{cls!r} must be a subclass of MFCL.data.Dataset to be "
                f"registered as {name!r}.")
        if name in _REGISTRY:
            raise ValueError(
                f"Dataset {name!r} is already registered to "
                f"{_REGISTRY[name].__name__}.")
        _REGISTRY[name] = cls
        return cls

    return decorator


def available_datasets() -> list[str]:
    """Return every registered dataset name, sorted."""
    return sorted(_REGISTRY)


def get_dataset_class(name: str) -> type[Dataset]:
    """
    Look up the class registered under ``name``.

    Raises:
        ValueError: with the list of available names when not found.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(available_datasets()) or "<none registered>"
        raise ValueError(
            f"Unknown dataset {name!r}. Available datasets: {known}."
        ) from None


def create_dataset(config: Any) -> Dataset:
    """
    Build the :class:`Dataset` described by a configuration.

    Reads ``config.dataset.type``, ``config.dataset.noise_levels``,
    ``config.dataset.num_samples`` and ``config.dataset.options`` (if the
    field exists) and instantiates the class registered under ``type``.

    Args:
        config: a ``MFCL.config.Config`` instance (a plain ``dict`` with a
            ``"dataset"`` key also works).

    Returns:
        A ready-to-use dataset instance.
    """
    dataset_cfg = _field(config, "dataset", default=config)
    name = _field(dataset_cfg, "type")
    if name is None:
        raise ValueError("Configuration has no `dataset.type` field.")
    cls = get_dataset_class(name)
    options = _field(dataset_cfg, "options", default=None) or {}
    return cls(
        noise_levels=_field(dataset_cfg, "noise_levels"),
        num_samples=_field(dataset_cfg, "num_samples"),
        **dict(options),
    )


def _field(cfg: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a Pydantic model or a mapping."""
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)
