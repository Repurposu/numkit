"""numkit: a numerical linear algebra toolkit built on NumPy.

The goal of this project is to implement the workhorse algorithms of
numerical linear algebra -- factorizations, linear solvers, least squares,
eigenvalues and singular values -- in readable Python, with enough tests
to trust the results. It started as a study companion for a graduate
numerical analysis course and grew into a small library.
"""

__version__ = "0.1.0"

from numkit import analysis, linalg, lstsq, solvers, utils
from numkit.linalg import determinant, solve

__all__ = [
    "__version__",
    "analysis",
    "determinant",
    "linalg",
    "lstsq",
    "solve",
    "solvers",
    "utils",
]
