"""Builders for classic test matrices."""

import numpy as np

__all__ = ["hilbert"]


def hilbert(n):
    """Return the ``n x n`` Hilbert matrix.

    The Hilbert matrix has entries ``H[i, j] = 1 / (i + j + 1)`` using
    zero-based indices. It is symmetric positive definite but notoriously
    ill-conditioned, which makes it a standard stress test for numerical
    algorithms.

    Parameters
    ----------
    n : int
        Size of the matrix.

    Returns
    -------
    numpy.ndarray
        The ``n x n`` Hilbert matrix.
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    k = np.arange(n)
    return 1.0 / (k[:, None] + k[None, :] + 1)
