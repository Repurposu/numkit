"""Forward and back substitution for triangular systems."""

import numpy as np

from ..utils import as_float_array, require_square, require_vector

__all__ = ["back_substitution", "forward_substitution"]


def forward_substitution(l, b):
    """Solve ``L y = b`` for lower triangular ``L``.

    Entries of ``y`` are computed top to bottom; each one only depends on
    entries already known, which is what makes the sweep ``O(n^2)``.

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
    y = np.empty(n)
    for i in range(n):
        y[i] = (b[i] - l[i, :i] @ y[:i]) / l[i, i]
    return y


def back_substitution(u, b):
    """Solve ``U x = b`` for upper triangular ``U``.

    Entries of ``x`` are computed bottom to top, mirroring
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
    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - u[i, i + 1:] @ x[i + 1:]) / u[i, i]
    return x
