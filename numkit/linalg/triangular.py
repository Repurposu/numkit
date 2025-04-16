"""Forward and back substitution for triangular systems."""

import numpy as np

from ..utils import require_square, require_vector

__all__ = ["back_substitution", "forward_substitution"]


def forward_substitution(l, b):
    """Solve ``L y = b`` for lower triangular ``L``.

    This is the column-oriented form of the sweep: once ``y[i]`` is known,
    its contribution is subtracted from every remaining equation in one
    vectorized update. That does the same ``O(n^2)`` work as the row form
    but with far fewer Python-level operations.

    Parameters
    ----------
    l : array_like
        Square lower triangular matrix. Entries above the diagonal are
        ignored.
    b : array_like
        Right-hand side vector.

    Returns
    -------
    numpy.ndarray
        Solution vector ``y``.
    """
    l = require_square(l, name="L")
    n = l.shape[0]
    b = require_vector(b, size=n)
    y = b.copy()
    for i in range(n):
        y[i] /= l[i, i]
        if i + 1 < n:
            y[i + 1:] -= l[i + 1:, i] * y[i]
    return y


def back_substitution(u, b):
    """Solve ``U x = b`` for upper triangular ``U``.

    Column-oriented sweep from the bottom up, mirroring
    :func:`forward_substitution`.

    Parameters
    ----------
    u : array_like
        Square upper triangular matrix. Entries below the diagonal are
        ignored.
    b : array_like
        Right-hand side vector.

    Returns
    -------
    numpy.ndarray
        Solution vector ``x``.
    """
    u = require_square(u, name="U")
    n = u.shape[0]
    b = require_vector(b, size=n)
    x = b.copy()
    for i in range(n - 1, -1, -1):
        x[i] /= u[i, i]
        if i > 0:
            x[:i] -= u[:i, i] * x[i]
    return x
