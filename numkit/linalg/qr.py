"""QR factorization by Gram-Schmidt orthogonalization.

A QR factorization writes ``A = Q R`` with orthonormal columns in ``Q``
and an upper triangular ``R``. It is the workhorse for least squares
problems and the basis of the QR eigenvalue algorithm.
"""

import numpy as np

from ..utils import as_float_array

__all__ = ["gram_schmidt"]


def gram_schmidt(a):
    """QR factorization by classical Gram-Schmidt orthogonalization.

    Each column of ``A`` is projected against all previously computed
    ``q`` vectors (using the *original* column each time) and the leftover
    is normalized. Classical Gram-Schmidt is mathematically correct but
    loses orthogonality in floating point for ill-conditioned inputs; a
    modified variant is coming.

    Parameters
    ----------
    a : array_like
        Matrix with at least as many rows as columns.

    Returns
    -------
    q : numpy.ndarray
        Matrix with orthonormal columns, shape ``(m, n)``.
    r : numpy.ndarray
        Upper triangular matrix, shape ``(n, n)``.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the columns of ``a`` are linearly dependent.
    """
    a = as_float_array(a, name="A")
    m, n = a.shape
    if m < n:
        raise ValueError(
            f"A must have at least as many rows as columns, got shape {a.shape}"
        )
    tol = 10.0 * m * np.finfo(float).eps * float(np.abs(a).max())
    q = np.zeros((m, n))
    r = np.zeros((n, n))
    for j in range(n):
        v = a[:, j].copy()
        for i in range(j):
            r[i, j] = q[:, i] @ a[:, j]
            v -= r[i, j] * q[:, i]
        norm_v = float(np.linalg.norm(v))
        if norm_v <= tol:
            raise np.linalg.LinAlgError(
                "columns of A are linearly dependent"
            )
        r[j, j] = norm_v
        q[:, j] = v / norm_v
    return q, r
