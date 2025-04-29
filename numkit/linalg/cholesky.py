"""Cholesky factorization for symmetric positive definite matrices.

When ``A`` is symmetric positive definite (SPD), elimination can be done
in roughly half the work of LU and without any pivoting: the factors have
the special form ``A = L L^T``. The algorithm costs about ``n^3 / 3``
flops, half of LU's ``2 n^3 / 3``, because each step only touches one
triangle of the matrix.
"""

import numpy as np

from ..utils import require_square, require_vector
from .triangular import back_substitution, forward_substitution

__all__ = ["cholesky", "cholesky_solve", "log_determinant_spd"]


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


def cholesky_solve(l, b):
    """Solve ``A x = b`` given the Cholesky factor of ``A``.

    Since ``A = L L^T``, the system becomes two triangular solves:
    ``L y = b`` followed by ``L^T x = y``.

    Parameters
    ----------
    l : array_like
        Cholesky factor as returned by :func:`cholesky`.
    b : array_like
        Right-hand side vector.

    Returns
    -------
    numpy.ndarray
        Solution vector ``x``.
    """
    l = require_square(l, name="L")
    b = require_vector(b, size=l.shape[0])
    y = forward_substitution(l, b)
    return back_substitution(l.T, y)


def log_determinant_spd(a):
    """Natural log of the determinant of a symmetric positive definite matrix.

    Working with the log avoids overflow for large systems: the
    determinant is the square of the product of the Cholesky diagonal, so
    its log is ``2 * sum(log(diag(L)))``.

    Parameters
    ----------
    a : array_like
        Symmetric positive definite input matrix.

    Returns
    -------
    float
        ``log(det(a))``.
    """
    l = cholesky(a)
    return float(2.0 * np.sum(np.log(np.diag(l))))
