"""Stationary iterative solvers for linear systems.

Stationary methods split ``A = M - N`` with ``M`` easy to invert and
iterate ``x_{k+1} = M^{-1} N x_k + M^{-1} b``. They converge exactly when
the spectral radius of the iteration matrix ``M^{-1} N`` is below one; a
handy sufficient condition for Jacobi and Gauss-Seidel is that ``A`` is
strictly diagonally dominant.

All solvers in this module stop when the residual norm ``||b - A x||``
drops below ``tol * ||b||`` (or ``tol`` in absolute terms when
``b = 0``) and record the residual of every iterate, including the
initial guess, in ``residual_history``.
"""

from dataclasses import dataclass, field

import numpy as np

from ..utils import require_square, require_vector

__all__ = [
    "IterativeResult",
    "conjugate_gradient",
    "gauss_seidel",
    "jacobi",
    "sor",
]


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
    residual_history : list of float
        Residual norm ``||b - A x_k||`` of every iterate, starting with
        the initial guess. Its length is ``iterations + 1``.
    """

    x: np.ndarray
    converged: bool
    iterations: int
    residual_history: list = field(default_factory=list)


def _residual_cutoff(b, tol):
    """Absolute residual cutoff for a relative tolerance ``tol``."""
    norm_b = float(np.linalg.norm(b))
    return tol * norm_b if norm_b > 0.0 else tol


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
        Relative residual tolerance: stop when
        ``||b - A x|| <= tol * ||b||``.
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
    cutoff = _residual_cutoff(b, tol)
    history = [float(np.linalg.norm(b - a @ x))]
    if history[0] <= cutoff:
        return IterativeResult(x, True, 0, history)
    for it in range(1, max_iter + 1):
        x = (b - off @ x) / diag
        history.append(float(np.linalg.norm(b - a @ x)))
        if history[-1] <= cutoff:
            return IterativeResult(x, True, it, history)
    return IterativeResult(x, False, max_iter, history)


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
        Relative residual tolerance: stop when
        ``||b - A x|| <= tol * ||b||``.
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
    cutoff = _residual_cutoff(b, tol)
    history = [float(np.linalg.norm(b - a @ x))]
    if history[0] <= cutoff:
        return IterativeResult(x, True, 0, history)
    for it in range(1, max_iter + 1):
        for i in range(n):
            left = a[i, :i] @ x[:i]
            right = a[i, i + 1:] @ x[i + 1:]
            x[i] = (b[i] - left - right) / a[i, i]
        history.append(float(np.linalg.norm(b - a @ x)))
        if history[-1] <= cutoff:
            return IterativeResult(x, True, it, history)
    return IterativeResult(x, False, max_iter, history)


def sor(a, b, omega=1.5, x0=None, tol=1e-8, max_iter=1000):
    """Solve ``A x = b`` with successive over-relaxation (SOR).

    SOR is Gauss-Seidel with a relaxation parameter: the Gauss-Seidel
    update is extrapolated by ``omega``. With ``omega = 1`` this is
    exactly Gauss-Seidel; ``1 < omega < 2`` over-relaxes and can converge
    substantially faster on model problems such as discretized Poisson
    equations. The method can only converge for ``0 < omega < 2``.

    Parameters
    ----------
    a : array_like
        Square coefficient matrix with nonzero diagonal.
    b : array_like
        Right-hand side vector.
    omega : float, optional
        Relaxation parameter in ``(0, 2)``.
    x0 : array_like, optional
        Initial guess. Defaults to the zero vector.
    tol : float, optional
        Relative residual tolerance: stop when
        ``||b - A x|| <= tol * ||b||``.
    max_iter : int, optional
        Maximum number of sweeps.

    Returns
    -------
    IterativeResult
    """
    if not 0.0 < omega < 2.0:
        raise ValueError(f"omega must be in (0, 2), got {omega}")
    a = require_square(a)
    n = a.shape[0]
    b = require_vector(b, size=n)
    diag = np.diag(a)
    if np.any(diag == 0.0):
        raise ValueError("the diagonal of A contains zeros")
    x = np.zeros(n) if x0 is None else require_vector(x0, size=n).copy()
    cutoff = _residual_cutoff(b, tol)
    history = [float(np.linalg.norm(b - a @ x))]
    if history[0] <= cutoff:
        return IterativeResult(x, True, 0, history)
    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            left = a[i, :i] @ x[:i]
            right = a[i, i + 1:] @ x_old[i + 1:]
            gs = (b[i] - left - right) / a[i, i]
            x[i] = (1.0 - omega) * x_old[i] + omega * gs
        history.append(float(np.linalg.norm(b - a @ x)))
        if history[-1] <= cutoff:
            return IterativeResult(x, True, it, history)
    return IterativeResult(x, False, max_iter, history)


def conjugate_gradient(a, b, x0=None, tol=1e-8, max_iter=None):
    """Solve ``A x = b`` with the conjugate gradient method.

    CG is a Krylov subspace method for symmetric positive definite
    systems. In exact arithmetic it finds the solution in at most ``n``
    iterations; in floating point it is used as an iterative method whose
    cost per step is one matrix-vector product. Convergence speed is
    governed by the condition number: roughly ``sqrt(kappa(A))`` governs
    the asymptotic rate, so ill-conditioned systems need a preconditioner
    (not implemented here).

    Parameters
    ----------
    a : array_like
        Symmetric positive definite coefficient matrix.
    b : array_like
        Right-hand side vector.
    x0 : array_like, optional
        Initial guess. Defaults to the zero vector. A good guess (for
        example from a coarser discretization) can cut the iteration
        count dramatically.
    tol : float, optional
        Relative residual tolerance: stop when
        ``||b - A x|| <= tol * ||b||``.
    max_iter : int, optional
        Maximum number of iterations. Defaults to ``10 * n``.

    Returns
    -------
    IterativeResult

    Raises
    ------
    ValueError
        If ``a`` is not symmetric.
    numpy.linalg.LinAlgError
        If ``a`` behaves non-positively-definite during the iteration.
    """
    a = require_square(a)
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError("conjugate gradient requires a symmetric matrix")
    n = a.shape[0]
    b = require_vector(b, size=n)
    if max_iter is None:
        max_iter = 10 * n
    x = np.zeros(n) if x0 is None else require_vector(x0, size=n).copy()
    cutoff = _residual_cutoff(b, tol)
    r = b - a @ x
    history = [float(np.linalg.norm(r))]
    if history[0] <= cutoff:
        return IterativeResult(x, True, 0, history)
    p = r.copy()
    rs = float(r @ r)
    for it in range(1, max_iter + 1):
        ap = a @ p
        pap = float(p @ ap)
        if pap <= 0.0:
            raise np.linalg.LinAlgError(
                "matrix does not look positive definite"
            )
        alpha = rs / pap
        x = x + alpha * p
        r = r - alpha * ap
        history.append(float(np.linalg.norm(r)))
        if history[-1] <= cutoff:
            return IterativeResult(x, True, it, history)
        rs_new = float(r @ r)
        p = r + (rs_new / rs) * p
        rs = rs_new
    return IterativeResult(x, False, max_iter, history)
