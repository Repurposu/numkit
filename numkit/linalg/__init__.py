"""Matrix factorizations and eigenvalue algorithms.

This subpackage collects the decompositions that most of numerical linear
algebra is built on: LU, Cholesky, QR, eigendecompositions and the SVD.
"""

from .cholesky import cholesky
from .lu import determinant, inverse, lu_decompose, lu_solve, solve
from .triangular import back_substitution, forward_substitution

__all__ = [
    "back_substitution",
    "cholesky",
    "determinant",
    "forward_substitution",
    "inverse",
    "lu_decompose",
    "lu_solve",
    "solve",
]
