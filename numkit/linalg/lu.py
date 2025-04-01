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

from ..utils import require_square

__all__ = ["lu_decompose"]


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

    Notes
    -----
    If a zero pivot is encountered the elimination of that column is
    skipped, which leaves ``U`` singular. A later change will turn this
    into an explicit error.
    """
    a = require_square(a)
    n = a.shape[0]
    l = np.eye(n)
    u = a.copy()
    p = np.eye(n)
    for k in range(n - 1):
        pivot_row = k + int(np.argmax(np.abs(u[k:, k])))
        if pivot_row != k:
            u[[k, pivot_row], :] = u[[pivot_row, k], :]
            p[[k, pivot_row], :] = p[[pivot_row, k], :]
            # multipliers already stored in L must be swapped along with
            # the rows they were computed for
            if k > 0:
                l[[k, pivot_row], :k] = l[[pivot_row, k], :k]
        pivot = u[k, k]
        if pivot == 0.0:
            continue
        multipliers = u[k + 1:, k] / pivot
        l[k + 1:, k] = multipliers
        u[k + 1:, k:] -= np.outer(multipliers, u[k, k:])
    return p, l, u
