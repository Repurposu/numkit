"""Condition numbers for square and rectangular matrices."""

import numpy as np

from ..utils import as_float_array

__all__ = ["cond"]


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
