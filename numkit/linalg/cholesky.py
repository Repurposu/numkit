"""Cholesky factorization for symmetric positive definite matrices.

When ``A`` is symmetric positive definite (SPD), elimination can be done
in roughly half the work of LU and without any pivoting: the factors have
the special form ``A = L L^T``. The algorithm costs about ``n^3 / 3``
flops, half of LU's ``2 n^3 / 3``, because each step only touches one
triangle of the matrix.
"""

import numpy as np

from ..utils import require_square, require_vector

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
        If the matrix is not symmetric or not positive definite.
    """
    a = require_square(a)
    n = a.shape[0]
    l = np.zeros((n, n))
    for j in range(n):
        s = a[j, j] - l[j, :j] @ l[j, :j]
        if s <= 0.0:
            raise ValueError("matrix is not positive definite")
        l[j, j] = np.sqrt(s)
        if j + 1 < n:
            l[j + 1:, j] = (
                a[j + 1:, j] - l[j + 1:, :j] @ l[j, :j]
            ) / l[j, j]
    return l
