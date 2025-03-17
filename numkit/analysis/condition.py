"""Condition numbers and numerical rank for matrices."""

import numpy as np

from ..utils import as_float_array

__all__ = ["cond", "rank"]


def cond(a, p=2):
    """Compute the condition number of a matrix.

    The condition number ``kappa(A) = ||A|| * ||A^{-1}||`` measures how
    sensitively the solution of ``A x = b`` reacts to perturbations in the
    data. A large condition number means the problem is ill-conditioned:
    small relative errors in the input can become large relative errors in
    the answer.

    Parameters
    ----------
    a : array_like
        Input matrix (2-D, may be rectangular).
    p : {2, "fro"}, optional
        Norm to use. Both variants are computed from the singular values,
        so no explicit inverse is formed.

    Returns
    -------
    float
        The condition number. ``numpy.inf`` if the matrix is singular.

    Raises
    ------
    ValueError
        If ``a`` is empty or ``p`` is unsupported.
    """
    a = as_float_array(a, name="A")
    if a.size == 0:
        raise ValueError("A must be non-empty")
    s = np.linalg.svd(a, compute_uv=False)
    smax, smin = float(s[0]), float(s[-1])
    if p == 2:
        if smin == 0.0:
            return np.inf
        return smax / smin
    if p == "fro":
        if smin == 0.0:
            return np.inf
        num = float(np.sqrt(np.sum(s * s)))
        inv = float(np.sqrt(np.sum(1.0 / (s * s))))
        return num * inv
    raise ValueError(f"unsupported norm {p!r}; use 2 or 'fro'")


def rank(a, tol=None):
    """Estimate the numerical rank of a matrix.

    The rank is the number of singular values above a tolerance. Singular
    values decay continuously for noisy data, so "rank" always depends on
    what you consider zero; the default tolerance follows the same
    convention as ``numpy.linalg.matrix_rank``.

    Parameters
    ----------
    a : array_like
        Input matrix (2-D).
    tol : float, optional
        Singular values larger than ``tol`` are counted. Defaults to
        ``max(m, n) * eps * sigma_max``.

    Returns
    -------
    int
        Estimated numerical rank.
    """
    a = as_float_array(a, name="A")
    # TODO: switch to the numkit SVD once it exists.
    s = np.linalg.svd(a, compute_uv=False)
    if s.size == 0:
        return 0
    if tol is None:
        tol = max(a.shape) * np.finfo(float).eps * float(s[0])
    return int(np.sum(s > tol))
