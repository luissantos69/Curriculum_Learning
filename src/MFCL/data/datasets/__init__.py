"""Built-in datasets — importing this package populates the registry."""

from . import burgers, darcy, fracture, heat, ode, synthetic  # noqa: F401
from .burgers import Burgers
from .darcy import Darcy
from .fracture import HydraulicFracture
from .heat import Heat
from .ode import SimpleODE, SimpleODESPL
from .synthetic import SyntheticRegression

__all__ = [
    "SyntheticRegression",
    "SimpleODE",
    "SimpleODESPL",
    "Darcy",
    "Heat",
    "Burgers",
    "HydraulicFracture",
]
