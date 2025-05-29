"""QR factorization by Gram-Schmidt orthogonalization and Householder
reflections.

A QR factorization writes ``A = Q R`` with orthonormal columns in ``Q``
and an upper triangular ``R``. It is the workhorse for least squares
problems and the basis of the QR eigenvalue algorithm.

Gram-Schmidt builds ``Q`` column by column and is easy to read, but even
the modified variant loses some orthogonality on ill-conditioned inputs:
classical Gram-Schmidt loses orthogonality like ``kappa(A)^2 * eps``,
modified Gram-Schmidt like ``kappa(A) * eps`` (see Bjorck, *Numerical
Methods for Least Squares Problems*). Householder reflections zero out
whole subcolumns at once and are backward stable regardless of
conditioning, which is why production codes use them; the comparison is
worked out nicely in Trefethen & Bau, *Numerical Linear Algebra*,
Lecture 8-9.
"""

import numpy as np

from ..utils import as_float_array, require_square, require_vector
from .triangular import back_substitution

__all__ = ["gram_schmidt", "householder_qr", "qr_solve"]


def _validate_tall(a):
    """Coerce ``a`` to floats and check that it has at least as many rows
    as columns, as all QR routines in this module require."""
    a = as_float_array(a, name="A")
    if a.shape[0] < a.shape[1]:
        raise ValueError(
            f"A must have at least as many rows as columns, got shape {a.shape}"
        )
    return a


def gram_schmidt(a, method="classical"):
    """QR factorization by Gram-Schmidt orthogonalization.

    Two variants are available:

    * ``"classical"`` projects each column against the previous ``q``
      vectors using the *original* column. It is cheap and simple but
      loses orthogonality badly in floating point when the columns of
      ``A`` are nearly dependent.
    * ``"modified"`` reprojects against the vector that is being built up
      (the residual after earlier projections). The operation count is the
      same, but the rounding errors behave much better: the loss of
      orthogonality grows like ``kappa(A)`` instead of ``kappa(A)^2``.

    Parameters
    ----------
    a : array_like
        Matrix with at least as many rows as columns.
    method : {"classical", "modified"}, optional
        Which orthogonalization scheme to use.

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
    if method not in ("classical", "modified"):
        raise ValueError(f"unknown method {method!r}")
    a = _validate_tall(a)
    m, n = a.shape
    tol = 10.0 * m * np.finfo(float).eps * float(np.abs(a).max())
    q = np.zeros((m, n))
    r = np.zeros((n, n))
    for j in range(n):
        v = a[:, j].copy()
        for i in range(j):
            if method == "classical":
                r[i, j] = q[:, i] @ a[:, j]
            else:
                r[i, j] = q[:, i] @ v
            v -= r[i, j] * q[:, i]
        norm_v = float(np.linalg.norm(v))
        if norm_v <= tol:
            raise np.linalg.LinAlgError(
                "columns of A are linearly dependent"
            )
        r[j, j] = norm_v
        q[:, j] = v / norm_v
    return q, r


def householder_qr(a, mode="reduced"):
    """QR factorization by Householder reflections.

    Each reflector ``H_k = I - 2 v v^T`` zeros all entries below the
    diagonal in column ``k``. Applying ``n`` of them in sequence turns
    ``A`` into ``R``, and the product of the same reflectors applied to
    the identity gives ``Q``.

    Parameters
    ----------
    a : array_like
        Matrix with at least as many rows as columns.
    mode : {"reduced", "full"}, optional
        In ``"reduced"`` mode (default) ``Q`` has shape ``(m, n)`` with
        orthonormal *columns* and ``R`` is ``n x n``. In ``"full"`` mode
        ``Q`` is a square orthogonal ``(m, m)`` matrix and ``R`` is
        trapezoidal ``(m, n)``. The reduced form is enough for solving
        and least squares; the full form is needed when the orthogonal
        complement of the column space matters.

    Returns
    -------
    q : numpy.ndarray
        Orthogonal factor.
    r : numpy.ndarray
        Upper triangular factor.
    """
    if mode not in ("reduced", "full"):
        raise ValueError(f"unknown mode {mode!r}")
    a = _validate_tall(a)
    m, n = a.shape
    r = a.copy()
    q = np.eye(m)
    for k in range(n):
        x = r[k:, k]
        xnorm = float(np.linalg.norm(x))
        if xnorm == 0.0:
            continue
        v = x.copy()
        v[0] += np.copysign(xnorm, x[0])
        v /= float(np.linalg.norm(v))
        r[k:, k:] -= 2.0 * np.outer(v, v @ r[k:, k:])
        # floating point does not zero the eliminated entries exactly;
        # set them by hand so R is exactly trapezoidal
        r[k + 1:, k] = 0.0
        q[:, k:] -= 2.0 * np.outer(q[:, k:] @ v, v)
    if mode == "reduced":
        return q[:, :n], r[:n, :]
    return q, r


def qr_solve(a, b):
    """Solve a square linear system ``A x = b`` through a QR factorization.

    With ``A = Q R`` and square orthogonal ``Q``, the system reduces to
    the triangular one ``R x = Q^T b``. This is slower than LU by a
    constant factor but noticeably more robust when ``A`` is close to
    singular.

    Parameters
    ----------
    a : array_like
        Square coefficient matrix.
    b : array_like
        Right-hand side vector.

    Returns
    -------
    numpy.ndarray
        Solution vector ``x``.
    """
    a = require_square(a)
    b = require_vector(b, size=a.shape[0])
    q, r = householder_qr(a, mode="reduced")
    n = a.shape[0]
    tol = n * np.finfo(float).eps * float(np.abs(a).max())
    if np.any(np.abs(np.diag(r)) <= tol):
        raise np.linalg.LinAlgError(
            "matrix is singular (or numerically so)"
        )
    return back_substitution(r, q.T @ b)
