"""Input validation helpers shared across the library."""

import numpy as np

__all__ = [
    "as_float_array",
    "require_square",
    "require_vector",
    "require_same_rows",
]


def as_float_array(a, ndim=2, name="A"):
    """Convert ``a`` to a float ndarray and check its number of dimensions.

    Parameters
    ----------
    a : array_like
        Input data, anything ``numpy.asarray`` understands.
    ndim : int, optional
        Expected number of dimensions (default 2).
    name : str, optional
        Name used in error messages.

    Returns
    -------
    numpy.ndarray
        A float array with the expected dimensionality. A copy is made
        whenever the input is not already a float array.
    """
    arr = np.asarray(a, dtype=float)
    if arr.ndim != ndim:
        raise ValueError(
            f"{name} must be {ndim}-dimensional, got shape {arr.shape}"
        )
    return arr


def require_square(a, name="A"):
    """Validate that ``a`` is a square 2-D matrix and return it as floats."""
    a = as_float_array(a, ndim=2, name=name)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be square, got shape {a.shape}")
    return a


def require_vector(b, size=None, name="b"):
    """Validate a 1-D right-hand side, optionally of a given length."""
    b = as_float_array(b, ndim=1, name=name)
    if size is not None and b.shape[0] != size:
        raise ValueError(f"{name} must have length {size}, got {b.shape[0]}")
    return b


def require_same_rows(a, b, names=("A", "b")):
    """Check that ``a`` and ``b`` have the same number of rows."""
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"{names[0]} has {a.shape[0]} rows but {names[1]} has "
            f"{b.shape[0]} entries"
        )


def require_symmetric(a, name="A"):
    """Validate that ``a`` is a square, symmetric matrix.

    Symmetry is checked with a small tolerance
    (``rtol=1e-10, atol=1e-12``) so that matrices produced by rounding
    heavy computations still pass.
    """
    a = require_square(a, name=name)
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    return a
