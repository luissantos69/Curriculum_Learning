"""
Data layer of MFCL.

Two layers live here:

* **New API** — :class:`Dataset` (abstract base class), the
  :func:`register_dataset` decorator and the :func:`create_dataset` factory.
  New code should build datasets through this API::

      from MFCL.data import Dataset, register_dataset

      @register_dataset("my_problem")
      class MyProblem(Dataset):
          def get_data_problem(self, level, num_samples, test):
              ...
              return ((x_branch, x_trunk), y)

* **Legacy API** — the module-level functions shipped since v1.0.0
  (:func:`get_data`, :func:`generate_data`, :func:`get_data_ODE`, …).  They
  keep their historical signatures and delegate to the registered classes;
  treat them as wrappers and migrate to :class:`Dataset` when you touch
  your code.

Importing this package registers the built-in datasets, so
:func:`available_datasets` lists them right away.
"""

from .base import DATA_ROOT, DataError, Dataset
from .registry import (
    available_datasets,
    create_dataset,
    get_dataset_class,
    register_dataset,
)
from . import datasets as _datasets  # noqa: F401  (populates the registry)
from .legacy import (
    PWD,
    clear_facade_cache,
    generate_data,
    get_data,
    get_data_Darcy,
    get_data_Heat,
    get_data_ODE,
    get_data_ODE_spl,
    get_data_burgers,
    get_data_hydraulic_fracture,
    get_test_data,
)

__all__ = [
    # new API
    "Dataset",
    "DataError",
    "DATA_ROOT",
    "register_dataset",
    "create_dataset",
    "get_dataset_class",
    "available_datasets",
    # legacy API
    "PWD",
    "get_data",
    "generate_data",
    "get_data_ODE",
    "get_data_ODE_spl",
    "get_data_Darcy",
    "get_data_Heat",
    "get_data_burgers",
    "get_data_hydraulic_fracture",
    "get_test_data",
    "clear_facade_cache",
]
