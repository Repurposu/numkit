"""Matrix factorizations and eigenvalue algorithms.

This subpackage collects the decompositions that most of numerical linear
algebra is built on: LU, Cholesky, QR, eigendecompositions and the SVD.
"""

from .cholesky import cholesky, cholesky_solve, log_determinant_spd
from .eig import (
    EigIterationResult,
    inverse_iteration,
    eigh,
    power_iteration,
    qr_algorithm,
    tridiagonalize,
)
from .lu import determinant, inverse, lu_decompose, lu_solve, solve
from .qr import gram_schmidt, householder_qr, qr_solve
from .svd import pinv, svd
from .triangular import back_substitution, forward_substitution

__all__ = [
    "EigIterationResult",
    "back_substitution",
    "cholesky",
    "cholesky_solve",
    "determinant",
    "eigh",
    "forward_substitution",
    "gram_schmidt",
    "householder_qr",
    "inverse_iteration",
    "inverse",
    "log_determinant_spd",
    "lu_decompose",
    "lu_solve",
    "pinv",
    "power_iteration",
    "qr_algorithm",
    "qr_solve",
    "solve",
    "svd",
    "tridiagonalize",
]
