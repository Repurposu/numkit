"""Matrix norms implemented from their definitions."""

import numpy as np

from ..utils import as_float_array

__all__ = ["norm_1", "norm_frobenius", "norm_inf"]


def norm_frobenius(a):
    """Return the Frobenius norm of ``a``.

    The Frobenius norm is the square root of the sum of squared entries,
    i.e. the Euclidean norm of the matrix seen as a long vector.

    Parameters
    ----------
    a : array_like
        Input matrix (2-D).

    Returns
    -------
    float
        ``sqrt(sum(a[i, j] ** 2))``.
    """
    a = as_float_array(a, name="A")
    return float(np.sqrt(np.sum(a * a)))


def norm_1(a):
    """Return the induced 1-norm of ``a``.

    The induced 1-norm is the maximum absolute column sum.

    Parameters
    ----------
    a : array_like
        Input matrix (2-D).

    Returns
    -------
    float
        ``max_j sum_i |a[i, j]|``.
    """
    a = as_float_array(a, name="A")
    return float(np.abs(a).sum(axis=0).max())


def norm_inf(a):
    """Return the induced infinity-norm of ``a``.

    The induced infinity-norm is the maximum absolute row sum.

    Parameters
    ----------
    a : array_like
        Input matrix (2-D).

    Returns
    -------
    float
        ``max_i sum_j |a[i, j]|``.
    """
    a = as_float_array(a, name="A")
    return float(np.abs(a).sum(axis=1).max())
