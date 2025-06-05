"""Stationary iterative solvers for linear systems.

Stationary methods split ``A = M - N`` with ``M`` easy to invert and
iterate ``x_{k+1} = M^{-1} N x_k + M^{-1} b``. They converge exactly when
the spectral radius of the iteration matrix ``M^{-1} N`` is below one; a
handy sufficient condition for Jacobi and Gauss-Seidel is that ``A`` is
strictly diagonally dominant.
"""

from dataclasses import dataclass

import numpy as np

from ..utils import require_square, require_vector

__all__ = ["IterativeResult", "gauss_seidel", "jacobi"]


@dataclass
class IterativeResult:
    """Outcome of an iterative solver run.

    Attributes
    ----------
    x : numpy.ndarray
        Best iterate found.
    converged : bool
        Whether the stopping criterion was met within ``max_iter``.
    iterations : int
        Number of iterations performed.
    """

    x: np.ndarray
    converged: bool
    iterations: int


def jacobi(a, b, x0=None, tol=1e-8, max_iter=1000):
    """Solve ``A x = b`` with Jacobi iteration.

    Every entry of the new iterate is computed from the *previous*
    iterate, which makes the method trivially parallel but slow to
    converge. Convergence is guaranteed when ``A`` is strictly diagonally
    dominant.

    Parameters
    ----------
    a : array_like
        Square coefficient matrix with nonzero diagonal.
    b : array_like
        Right-hand side vector.
    x0 : array_like, optional
        Initial guess. Defaults to the zero vector.
    tol : float, optional
        Stopping tolerance on the step ``||x_new - x||``.
    max_iter : int, optional
        Maximum number of sweeps.

    Returns
    -------
    IterativeResult
    """
    a = require_square(a)
    n = a.shape[0]
    b = require_vector(b, size=n)
    diag = np.diag(a)
    if np.any(diag == 0.0):
        raise ValueError("the diagonal of A contains zeros")
    x = np.zeros(n) if x0 is None else require_vector(x0, size=n).copy()
    off = a - np.diag(diag)
    converged = False
    iterations = max_iter
    for it in range(1, max_iter + 1):
        x_new = (b - off @ x) / diag
        if float(np.linalg.norm(x_new - x)) <= tol:
            x = x_new
            converged = True
            iterations = it
            break
        x = x_new
    return IterativeResult(x=x, converged=converged, iterations=iterations)


def gauss_seidel(a, b, x0=None, tol=1e-8, max_iter=1000):
    """Solve ``A x = b`` with Gauss-Seidel iteration.

    Unlike Jacobi, each entry is updated using the newest values already
    computed in the current sweep, which typically roughly squares the
    convergence rate. Convergence is guaranteed when ``A`` is strictly
    diagonally dominant (or symmetric positive definite).

    Parameters
    ----------
    a : array_like
        Square coefficient matrix with nonzero diagonal.
    b : array_like
        Right-hand side vector.
    x0 : array_like, optional
        Initial guess. Defaults to the zero vector.
    tol : float, optional
        Stopping tolerance on the step ``||x_new - x||``.
    max_iter : int, optional
        Maximum number of sweeps.

    Returns
    -------
    IterativeResult
    """
    a = require_square(a)
    n = a.shape[0]
    b = require_vector(b, size=n)
    diag = np.diag(a)
    if np.any(diag == 0.0):
        raise ValueError("the diagonal of A contains zeros")
    x = np.zeros(n) if x0 is None else require_vector(x0, size=n).copy()
    converged = False
    iterations = max_iter
    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            left = a[i, :i] @ x[:i]
            right = a[i, i + 1:] @ x_old[i + 1:]
            x[i] = (b[i] - left - right) / a[i, i]
        if float(np.linalg.norm(x - x_old)) <= tol:
            converged = True
            iterations = it
            break
    return IterativeResult(x=x, converged=converged, iterations=iterations)
