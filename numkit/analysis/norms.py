"""Matrix norms implemented from their definitions.

The induced norms (1-norm and infinity-norm) measure the largest factor by
which the matrix can stretch a vector measured in the corresponding vector
norm. The Frobenius norm instead treats the matrix as one long vector of
entries, and the spectral norm is the true worst-case stretching factor
over Euclidean unit vectors. These notions disagree in general, so every
function is explicit about which one it computes.
"""

import numpy as np

from ..utils import as_float_array

__all__ = ["norm_1", "norm_2", "norm_frobenius", "norm_inf"]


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


def norm_2(a):
    """Return the spectral norm of ``a``.

    The spectral norm is the largest singular value of ``a``: the maximum
    factor by which the matrix can stretch a unit vector.

    Computing it requires a singular value decomposition. For now we lean
    on NumPy's SVD; once numkit has its own SVD implementation this should
    switch over to it.

    Parameters
    ----------
    a : array_like
        Input matrix (2-D).

    Returns
    -------
    float
        Largest singular value of ``a``.
    """
    a = as_float_array(a, name="A")
    if a.size == 0:
        raise ValueError("A must be non-empty")
    s = np.linalg.svd(a, compute_uv=False)
    return float(s[0])
