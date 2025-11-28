"""Condition numbers and numerical rank for matrices.

A word of caution that motivates this module: floating point arithmetic
does not know about exact linear algebra. A matrix whose determinant is
mathematically nonzero can still be numerically singular for any practical
purpose, and a "rank" computed in floating point always depends on the
tolerance used to decide which singular values count as zero. The
functions here expose those tolerances instead of hiding them.
"""

import numpy as np

from ..utils import as_float_array, require_square

__all__ = ["cond", "rank", "singular_value_tol", "spectral_radius"]


def singular_value_tol(sigma, m, n):
    """Default tolerance for treating singular values as zero.

    Follows the convention of ``numpy.linalg.matrix_rank``:
    ``max(m, n) * eps * sigma_max`` where ``eps`` is machine precision
    for float64.

    Parameters
    ----------
    sigma : array_like
        Singular values (any order; only the maximum matters).
    m, n : int
        Dimensions of the original matrix.

    Returns
    -------
    float
        The cutoff tolerance.
    """
    sigma = np.asarray(sigma, dtype=float)
    if sigma.size == 0:
        return 0.0
    return max(m, n) * np.finfo(float).eps * float(sigma.max())


def cond(a, p=2):
    """Compute the condition number of a matrix.

    The condition number ``kappa(A) = ||A|| * ||A^{-1}||`` measures how
    sensitively the solution of ``A x = b`` reacts to perturbations in the
    data. A large condition number means the problem is ill-conditioned:
    small relative errors in the input can become large relative errors in
    the answer. As a rule of thumb, if ``kappa(A) = 10**k`` you can lose
    up to ``k`` decimal digits of accuracy just from solving the system.

    A matrix whose smallest singular value is at or below the default
    tolerance (see :func:`singular_value_tol`) is treated as singular and
    reported as ``numpy.inf``. Note that a mathematically singular matrix
    stored in floating point rarely has an *exactly* zero singular value;
    ``[[1, 2], [2, 4]]`` for example produces a tiny but nonzero one.
    Without the threshold the condition number would be large but finite,
    which is misleading.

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
        The condition number. ``numpy.inf`` if the matrix is numerically
        singular.

    Raises
    ------
    ValueError
        If ``a`` is empty or ``p`` is unsupported.
    """
    from ..linalg import svd

    a = as_float_array(a, name="A")
    if a.size == 0:
        raise ValueError("A must be non-empty")
    _, s, _ = svd(a)
    smax, smin = float(s[0]), float(s[-1])
    tol = singular_value_tol(s, a.shape[0], a.shape[1])
    if p == 2:
        if smin <= tol:
            return np.inf
        return smax / smin
    if p == "fro":
        if smin <= tol:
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
        ``max(m, n) * eps * sigma_max`` (see :func:`singular_value_tol`).

    Returns
    -------
    int
        Estimated numerical rank.
    """
    from ..linalg import svd

    a = as_float_array(a, name="A")
    _, s, _ = svd(a)
    if s.size == 0:
        return 0
    if tol is None:
        tol = singular_value_tol(s, a.shape[0], a.shape[1])
    return int(np.sum(s > tol))

def spectral_radius(a):
    """Return the spectral radius of a square matrix.

    The spectral radius ``rho(A) = max |eigenvalue|`` governs the
    convergence of stationary iterations: Jacobi or Gauss-Seidel
    converge exactly when the spectral radius of their iteration matrix
    is below one.

    Symmetric matrices use the internal ``eigh``; the nonsymmetric case
    falls back to NumPy's eigenvalues, since a general nonsymmetric
    eigensolver is out of scope for numkit.

    Parameters
    ----------
    a : array_like
        Square input matrix.

    Returns
    -------
    float
        Largest absolute eigenvalue.
    """
    import numpy as _np

    from ..linalg import eigh

    a = require_square(a)
    if _np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        eigvals, _ = eigh(a)
        return float(_np.max(_np.abs(eigvals)))
    eigvals = _np.linalg.eigvals(a)
    return float(_np.max(_np.abs(eigvals)))
