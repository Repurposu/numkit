"""LU factorization with partial pivoting.

Gaussian elimination is the classic direct solver. Factoring ``A`` into
``L`` and ``U`` costs ``O(n^3)``, but once the factors exist, solving
for any number of right-hand sides only costs ``O(n^2)`` each. Partial
pivoting (choosing the largest available entry in each column as pivot)
is what keeps the algorithm numerically stable in floating point; the
implementation follows the treatment in Golub & Van Loan, *Matrix
Computations*.
"""

import numpy as np

from ..utils import require_same_rows, require_square, require_vector
from .triangular import back_substitution, forward_substitution

__all__ = ["determinant", "inverse", "lu_decompose", "lu_solve", "solve"]


def lu_decompose(a):
    """Factor a square matrix as ``P @ A = L @ U``.

    Parameters
    ----------
    a : array_like
        Square input matrix.

    Returns
    -------
    p : numpy.ndarray
        Permutation matrix recording the row swaps made while pivoting.
    l : numpy.ndarray
        Unit lower triangular matrix (ones on the diagonal).
    u : numpy.ndarray
        Upper triangular matrix.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the matrix is singular, i.e. a pivot at or below the working
        tolerance is encountered. The tolerance scales with the size of
        the entries of ``a``: ``n * eps * max|a_ij|``.
    """
    a = require_square(a)
    n = a.shape[0]
    tol = n * np.finfo(float).eps * float(np.abs(a).max())
    l = np.eye(n)
    u = a.copy()
    p = np.eye(n)
    for k in range(n):
        pivot_row = k + int(np.argmax(np.abs(u[k:, k])))
        if pivot_row != k:
            u[[k, pivot_row], :] = u[[pivot_row, k], :]
            p[[k, pivot_row], :] = p[[pivot_row, k], :]
            # multipliers already stored in L must be swapped along with
            # the rows they were computed for
            if k > 0:
                l[[k, pivot_row], :k] = l[[pivot_row, k], :k]
        pivot = u[k, k]
        if abs(pivot) <= tol:
            raise np.linalg.LinAlgError(
                "matrix is singular (or numerically so)"
            )
        if k == n - 1:
            break
        multipliers = u[k + 1:, k] / pivot
        l[k + 1:, k] = multipliers
        u[k + 1:, k:] -= np.outer(multipliers, u[k, k:])
        # the division/multiplication above does not cancel exactly in
        # floating point; force the eliminated entries to zero so U is
        # exactly upper triangular
        u[k + 1:, k] = 0.0
    return p, l, u


def _permutation_sign(p):
    """Sign of a permutation matrix, via its cycle decomposition.

    A cycle of even length contributes a factor of -1 to the sign.
    """
    perm = np.argmax(p, axis=1)
    sign = 1
    visited = np.zeros(len(perm), dtype=bool)
    for i in range(len(perm)):
        if visited[i]:
            continue
        if perm[i] == i:
            visited[i] = True
            continue
        length = 0
        j = i
        while not visited[j]:
            visited[j] = True
            j = perm[j]
            length += 1
        if length % 2 == 0:
            sign *= -1
    return sign


def determinant(a):
    """Compute the determinant of a square matrix via its LU factors.

    Since ``P @ A = L @ U`` with ``det(L) = 1``, the determinant is the
    product of the diagonal of ``U`` times the sign of the permutation
    ``P``. This is far cheaper and more stable than cofactor expansion.

    Parameters
    ----------
    a : array_like
        Square input matrix.

    Returns
    -------
    float
        The determinant.
    """
    p, _, u = lu_decompose(a)
    return _permutation_sign(p) * float(np.prod(np.diag(u)))


def lu_solve(p, l, u, b):
    """Solve ``A x = b`` given the factors of ``A``.

    Uses the factorization ``P @ A = L @ U``: first apply the permutation
    to ``b``, then sweep forward through ``L`` and backward through ``U``.

    Parameters
    ----------
    p, l, u : numpy.ndarray
        Factors as returned by :func:`lu_decompose`.
    b : array_like
        Right-hand side vector.

    Returns
    -------
    numpy.ndarray
        Solution vector ``x``.
    """
    b = require_vector(b, size=l.shape[0])
    require_same_rows(p, b, names=("P", "b"))
    y = forward_substitution(l, p @ b)
    return back_substitution(u, y)


def solve(a, b):
    """Solve ``A x = b`` by LU factorization.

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
    p, l, u = lu_decompose(a)
    return lu_solve(p, l, u, b)


def inverse(a):
    """Compute the inverse of a square matrix via LU factorization.

    Each column of ``A^{-1}`` is the solution of ``A x = e_j``, so the
    inverse is obtained by solving against every column of the identity,
    reusing one factorization. This costs ``O(n^3)`` overall, like the
    factorization itself.

    Parameters
    ----------
    a : array_like
        Square, nonsingular input matrix.

    Returns
    -------
    numpy.ndarray
        The inverse matrix.
    """
    a = require_square(a)
    n = a.shape[0]
    p, l, u = lu_decompose(a)
    inv = np.empty((n, n))
    for j in range(n):
        e_j = np.zeros(n)
        e_j[j] = 1.0
        inv[:, j] = lu_solve(p, l, u, e_j)
    return inv
