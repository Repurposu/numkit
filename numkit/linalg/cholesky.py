"""Cholesky factorization for symmetric positive definite matrices.

When ``A`` is symmetric positive definite (SPD), elimination can be done
in roughly half the work of LU and without any pivoting: the factors have
the special form ``A = L L^T``. The algorithm costs about ``n^3 / 3``
flops, half of LU's ``2 n^3 / 3``, because each step only touches one
triangle of the matrix.
"""

import numpy as np

from ..utils import require_square

__all__ = ["cholesky"]


def cholesky(a):
    """Factor a symmetric positive definite matrix as ``A = L L^T``.

    Parameters
    ----------
    a : array_like
        Symmetric positive definite input matrix.

    Returns
    -------
    numpy.ndarray
        Lower triangular ``L`` with positive diagonal.

    Raises
    ------
    ValueError
        If the matrix is not symmetric.
    numpy.linalg.LinAlgError
        If the matrix is not numerically positive definite. A diagonal
        pivot at or below ``n * eps * max|a_ij|`` is treated as failure;
        in exact arithmetic SPD matrices never hit this, but in floating
        point a matrix that is merely positive *semidefinite* (or very
        close to it) can.
    """
    a = require_square(a)
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric")
    n = a.shape[0]
    scale = max(float(np.abs(a).max()), 1.0)
    tol = n * np.finfo(float).eps * scale
    l = np.zeros((n, n))
    for j in range(n):
        s = a[j, j] - l[j, :j] @ l[j, :j]
        if s <= tol:
            raise np.linalg.LinAlgError(
                "matrix is not numerically positive definite"
            )
        l[j, j] = np.sqrt(s)
        if j + 1 < n:
            l[j + 1:, j] = (
                a[j + 1:, j] - l[j + 1:, :j] @ l[j, :j]
            ) / l[j, j]
    return l
