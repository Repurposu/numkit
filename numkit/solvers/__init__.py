"""Direct and iterative solvers for linear systems.

The direct methods live in :mod:`numkit.linalg`; this subpackage holds the
iterative ones, which build up a solution by repeated refinement instead
of a fixed sequence of eliminations.
"""

from .iterative import (
    conjugate_gradient,
    gauss_seidel,
    gmres,
    jacobi,
    sor,
)
from .result import IterativeResult

__all__ = [
    "IterativeResult",
    "conjugate_gradient",
    "gauss_seidel",
    "gmres",
    "jacobi",
    "sor",
]
