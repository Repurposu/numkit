"""Least squares solvers for overdetermined linear systems.

Given ``A`` of shape ``(m, n)`` with ``m >= n`` and a right-hand side
``b``, the least squares problem asks for the ``x`` minimizing
``||b - A x||_2``. The minimizer always exists; it is unique exactly when
``A`` has full column rank. All solvers here assume full column rank and
raise ``LinAlgError`` otherwise.
"""

import numpy as np

from ..linalg import (
    back_substitution,
    cholesky,
    cholesky_solve,
    householder_qr,
)
from ..utils import as_float_array, require_vector

__all__ = ["lstsq_normal", "lstsq_qr"]


def _validate_lstsq_inputs(a, b):
    """Shared input checks for the least squares routines."""
    a = as_float_array(a, name="A")
    m, n = a.shape
    if m < n:
        raise ValueError(
            "least squares needs at least as many rows as columns, "
            f"got shape {a.shape}"
        )
    b = require_vector(b, size=m)
    return a, b


def lstsq_normal(a, b):
    """Solve the least squares problem via the normal equations.

    The minimizer satisfies ``A^T A x = A^T b``. The Gram matrix
    ``A^T A`` is symmetric positive definite when ``A`` has full column
    rank, so a Cholesky factorization solves it cheaply. The catch:
    forming ``A^T A`` squares the condition number, which costs roughly
    half the digits of accuracy for ill-conditioned problems.

    Parameters
    ----------
    a : array_like
        Coefficient matrix with shape ``(m, n)``, ``m >= n``, full
        column rank.
    b : array_like
        Right-hand side of length ``m``.

    Returns
    -------
    numpy.ndarray
        The least squares solution.
    """
    a, b = _validate_lstsq_inputs(a, b)
    gram = a.T @ a
    rhs = a.T @ b
    l = cholesky(gram)
    return cholesky_solve(l, rhs)


def lstsq_qr(a, b):
    """Solve the least squares problem via a QR factorization.

    With the reduced factorization ``A = Q R`` the residual norm becomes
    ``||Q^T b - R x||`` (orthogonal maps preserve norms), and the top
    ``n`` rows give the triangular system ``R x = (Q^T b)[:n]``. This is
    backward stable regardless of conditioning, at about twice the cost of
    the normal equations.

    Parameters
    ----------
    a : array_like
        Coefficient matrix with shape ``(m, n)``, ``m >= n``, full
        column rank.
    b : array_like
        Right-hand side of length ``m``.

    Returns
    -------
    numpy.ndarray
        The least squares solution.
    """
    a, b = _validate_lstsq_inputs(a, b)
    n = a.shape[1]
    q, r = householder_qr(a, mode="reduced")
    diag = np.abs(np.diag(r))
    tol = n * np.finfo(float).eps * float(np.abs(a).max())
    if np.any(diag <= tol):
        raise np.linalg.LinAlgError("A is rank deficient")
    return back_substitution(r, q.T @ b)
