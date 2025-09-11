"""Least squares solvers for overdetermined linear systems.

Given ``A`` of shape ``(m, n)`` with ``m >= n`` and a right-hand side
``b``, the least squares problem asks for the ``x`` minimizing
``||b - A x||_2``. The minimizer always exists; it is unique exactly when
``A`` has full column rank. All solvers here assume full column rank and
raise ``LinAlgError`` otherwise.

Choosing a method
-----------------
The normal equations are fastest but form ``A^T A``, whose condition
number is ``kappa(A)^2``: if ``A`` already loses ``d`` digits to
rounding, the normal equations can lose ``2 d``. A useful rule of thumb
from the course: for a problem with condition number ``10^k``, the normal
equations give about ``16 - 2 k`` correct digits while QR gives about
``16 - k`` (in double precision). Use the normal equations when the
system is well conditioned and you solve many of them; use QR when you
cannot afford to lose the extra digits. The SVD-based solver, which also
handles rank deficiency, will join this module once the SVD lands.
"""

from dataclasses import dataclass

import numpy as np

from ..linalg import (
    back_substitution,
    cholesky,
    cholesky_solve,
    householder_qr,
    svd,
)
from ..utils import as_float_array, require_vector, vandermonde

__all__ = [
    "LstsqResult",
    "lstsq_normal",
    "lstsq_qr",
    "lstsq_svd",
    "polyfit",
]


@dataclass
class LstsqResult:
    """Outcome of a least squares solve.

    Attributes
    ----------
    x : numpy.ndarray
        The least squares solution.
    residual_norm : float
        ``||b - A x||_2`` at the solution.
    rank : int
        Numerical column rank of ``A`` (equal to the number of columns
        for the solvers here, which require full rank).
    method : str
        Which algorithm produced the result.
    """

    x: np.ndarray
    residual_norm: float
    rank: int
    method: str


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
    x = cholesky_solve(l, rhs)
    return LstsqResult(
        x=x,
        residual_norm=float(np.linalg.norm(b - a @ x)),
        rank=a.shape[1],
        method="normal",
    )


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
    x = back_substitution(r, q.T @ b)
    return LstsqResult(
        x=x,
        residual_norm=float(np.linalg.norm(b - a @ x)),
        rank=n,
        method="qr",
    )


def polyfit(x, y, degree):
    """Fit a polynomial to data in the least squares sense.

    Finds the coefficients ``c_0 ... c_degree`` minimizing
    ``sum_i (y_i - sum_k c_k x_i^k)^2``. Coefficients are returned in
    ascending powers, so ``c[0]`` is the constant term.

    Parameters
    ----------
    x, y : array_like
        Sample points and observed values, same length.
    degree : int
        Polynomial degree. Needs at least ``degree + 1`` points.

    Returns
    -------
    numpy.ndarray
        Coefficient vector of length ``degree + 1``.
    """
    x = as_float_array(x, ndim=1, name="x")
    y = as_float_array(y, ndim=1, name="y")
    if x.shape != y.shape:
        raise ValueError(
            f"x and y must have the same length, got {x.shape[0]} and "
            f"{y.shape[0]}"
        )
    if degree < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    if x.size < degree + 1:
        raise ValueError(
            f"need at least degree + 1 = {degree + 1} points, got {x.size}"
        )
    return lstsq_qr(vandermonde(x, degree), y)


def lstsq_svd(a, b, tol=None):
    """Solve the least squares problem via the singular value decomposition.

    The SVD route applies the pseudoinverse: singular values below the
    cutoff are discarded instead of divided by. Unlike the normal
    equations and QR, this also handles rank deficient matrices, where it
    returns the minimum-norm minimizer. It is the most expensive of the
    three and the most trustworthy.

    Parameters
    ----------
    a : array_like
        Coefficient matrix with shape ``(m, n)``, ``m >= n``.
    b : array_like
        Right-hand side of length ``m``.
    tol : float, optional
        Singular values at or below ``tol`` are treated as zero.
        Defaults to ``max(m, n) * eps * sigma_max``.

    Returns
    -------
    LstsqResult
        With ``rank`` set to the number of singular values kept.
    """
    a, b = _validate_lstsq_inputs(a, b)
    m, n = a.shape
    u, s, vt = svd(a)
    if tol is None:
        tol = max(m, n) * np.finfo(float).eps * float(s[0]) if s.size else 0.0
    keep = s > tol
    s_inv = np.where(keep, 1.0 / np.maximum(s, 1e-300), 0.0)
    x = (vt.T * s_inv) @ (u.T @ b)
    return LstsqResult(
        x=x,
        residual_norm=float(np.linalg.norm(b - a @ x)),
        rank=int(np.sum(keep)),
        method="svd",
    )
