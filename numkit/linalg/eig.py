"""Eigenvalue algorithms for symmetric matrices.

Symmetric matrices are the friendly case of eigenvalue computation: all
eigenvalues are real, eigenvectors can be chosen orthonormal, and the
algorithms below exploit that structure. The general nonsymmetric case is
not attempted here.
"""

from dataclasses import dataclass

import numpy as np

from ..utils import require_square
from .lu import lu_decompose, lu_solve
from .qr import householder_qr

__all__ = [
    "EigIterationResult",
    "inverse_iteration",
    "power_iteration",
    "eigh",
    "qr_algorithm",
    "tridiagonalize",
]


@dataclass
class EigIterationResult:
    """Outcome of an iterative eigenvalue computation.

    Attributes
    ----------
    eigval : float
        Eigenvalue estimate (the Rayleigh quotient of ``eigvec``).
    eigvec : numpy.ndarray
        Eigenvector estimate, normalized to unit length.
    converged : bool
        Whether the stopping criterion was met within ``max_iter``.
    iterations : int
        Number of iterations performed.
    """

    eigval: float
    eigvec: np.ndarray
    converged: bool
    iterations: int


def _require_symmetric(a):
    a = require_square(a)
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric")
    return a


def power_iteration(a, tol=1e-8, max_iter=1000):
    """Find the dominant eigenpair of a symmetric matrix.

    Repeatedly applies ``A`` to a vector: the component along the
    eigenvector with the largest ``|eigenvalue|`` grows fastest, so the
    normalized iterates align with it. The eigenvalue is read off as the
    Rayleigh quotient ``x^T A x``. The method fails if the starting
    vector is exactly orthogonal to the dominant eigenspace, which the
    simple deterministic start below does not guard against.

    Convergence is judged on the residual ``||A x - lambda x||`` rather
    than on the change of the Rayleigh quotient: when the two largest
    eigenvalue magnitudes are close, the quotient can appear settled long
    before the vector has aligned.

    Parameters
    ----------
    a : array_like
        Symmetric input matrix.
    tol : float, optional
        Stop when successive Rayleigh quotients agree to this relative
        tolerance.
    max_iter : int, optional
        Maximum number of iterations.

    Returns
    -------
    EigIterationResult
    """
    a = require_square(a)
    n = a.shape[0]
    x = np.ones(n) / np.sqrt(n)
    eigval = float(x @ a @ x)
    converged = False
    iterations = max_iter
    for it in range(1, max_iter + 1):
        y = a @ x
        norm_y = float(np.linalg.norm(y))
        if norm_y == 0.0:
            # A x == 0 means x is an eigenvector with eigenvalue 0
            return EigIterationResult(0.0, x, True, it)
        x = y / norm_y
        new_eigval = float(x @ a @ x)
        residual = float(np.linalg.norm(a @ x - new_eigval * x))
        if residual <= tol * max(1.0, abs(new_eigval)):
            return EigIterationResult(new_eigval, x, True, it)
        eigval = new_eigval
    return EigIterationResult(eigval, x, converged, iterations)


def inverse_iteration(a, shift, tol=1e-10, max_iter=100):
    """Find the eigenpair closest to a given shift.

    Inverse iteration runs the power method on ``(A - shift I)^{-1}``,
    whose dominant eigenvalue corresponds to the eigenvalue of ``A``
    nearest the shift. One factorization of ``A - shift I`` is reused at
    every step, so each iteration only costs a triangular solve. Combined
    with a good shift (for example from the QR algorithm), this is how
    eigenvectors are computed in practice.

    Parameters
    ----------
    a : array_like
        Symmetric input matrix.
    shift : float
        Target value; the eigenvalue closest to it is found.
    tol : float, optional
        Stop when successive Rayleigh quotients agree to this relative
        tolerance.
    max_iter : int, optional
        Maximum number of iterations.

    Returns
    -------
    EigIterationResult

    Raises
    ------
    numpy.linalg.LinAlgError
        If the shift equals an eigenvalue exactly, so that
        ``A - shift I`` is singular.
    """
    a = require_square(a)
    n = a.shape[0]
    p, l, u = lu_decompose(a - shift * np.eye(n))
    x = np.ones(n) / np.sqrt(n)
    eigval = float(x @ a @ x)
    iterations = max_iter
    for it in range(1, max_iter + 1):
        y = lu_solve(p, l, u, x)
        norm_y = float(np.linalg.norm(y))
        if norm_y == 0.0:
            break
        x = y / norm_y
        new_eigval = float(x @ a @ x)
        if abs(new_eigval - eigval) <= tol * max(1.0, abs(new_eigval)):
            return EigIterationResult(new_eigval, x, True, it)
        eigval = new_eigval
    return EigIterationResult(eigval, x, False, iterations)


def tridiagonalize(a):
    """Reduce a symmetric matrix to tridiagonal form by Householder
    similarity transformations.

    Finds an orthogonal ``Q`` and tridiagonal ``T`` with
    ``A = Q T Q^T``. Similarity preserves eigenvalues, and subsequent QR
    iteration on a tridiagonal matrix is far cheaper than on a full one,
    so this reduction is the standard first step of symmetric eigensolvers.

    Parameters
    ----------
    a : array_like
        Symmetric input matrix.

    Returns
    -------
    t : numpy.ndarray
        Symmetric tridiagonal matrix.
    q : numpy.ndarray
        Orthogonal accumulation of the Householder reflectors.

    Raises
    ------
    ValueError
        If ``a`` is not symmetric.
    """
    a = _require_symmetric(a)
    n = a.shape[0]
    t = a.copy()
    q = np.eye(n)
    for k in range(n - 2):
        x = t[k + 1:, k]
        xnorm = float(np.linalg.norm(x))
        if xnorm == 0.0:
            continue
        v = x.copy()
        v[0] += np.copysign(xnorm, x[0])
        v /= float(np.linalg.norm(v))
        alpha = -float(np.copysign(xnorm, x[0]))
        sub = t[k + 1:, k + 1:]
        pvec = sub @ v
        c = float(v @ pvec)
        sub = (
            sub
            - 2.0 * np.outer(v, pvec)
            - 2.0 * np.outer(pvec, v)
            + 4.0 * c * np.outer(v, v)
        )
        t[k + 1:, k + 1:] = sub
        t[k + 1:, k] = 0.0
        t[k, k + 1:] = 0.0
        t[k + 1, k] = alpha
        t[k, k + 1] = alpha
        q[:, k + 1:] -= 2.0 * np.outer(q[:, k + 1:] @ v, v)
    return t, q


def qr_algorithm(a, shift=False, tol=1e-10, max_iter=1000):
    """Eigenvalues of a symmetric matrix by QR iteration.

    The iteration factors ``A_k = Q_k R_k`` and sets ``A_{k+1} = R_k Q_k``.
    Since ``A_{k+1} = Q_k^T A_k Q_k``, every step is a similarity
    transformation: eigenvalues are preserved while the matrix converges
    to diagonal form (for distinct eigenvalue magnitudes). The diagonal
    entries at convergence are the eigenvalues.

    With ``shift=True`` each step uses the Wilkinson shift: ``mu`` is
    the eigenvalue of the trailing ``2 x 2`` block that lies closest to
    its bottom-right entry. The factorization is then of ``A_k - mu I``
    and the next iterate is ``R_k Q_k + mu I``. The plain Rayleigh
    quotient shift ``mu = (A_k)[-1, -1]`` is faster to write down but
    can stall on some matrices; the Wilkinson shift avoids that and
    converges cubically once close to an eigenvalue.

    Subdiagonal entries that drop to the tolerance are zeroed and their
    block is split off (deflation), so subsequent steps only touch the
    part of the matrix that is still moving. Without deflation the shift
    keeps interacting with already-converged eigenvalues and progress
    becomes painfully slow.

    This version works on the full matrix and is intended as a readable
    reference; practical codes tridiagonalize first.

    Parameters
    ----------
    a : array_like
        Symmetric input matrix.
    shift : bool, optional
        Use the Wilkinson shift (recommended).
    tol : float, optional
        A subdiagonal entry ``t[i, i-1]`` counts as zero once it is at
        most ``tol * (|t[i-1, i-1]| + |t[i, i]|)``.
    max_iter : int, optional
        Maximum number of QR steps.

    Returns
    -------
    numpy.ndarray
        Eigenvalues in ascending order.
    """
    a = _require_symmetric(a)
    t = a.copy()
    n = a.shape[0]
    if n <= 1:
        return np.array([t[0, 0]]) if n == 1 else np.array([])

    def negligible(i):
        return abs(t[i, i - 1]) <= tol * (
            abs(t[i - 1, i - 1]) + abs(t[i, i])
        )

    iterations = 0
    m = n  # the active block is t[p:m, p:m]
    while m > 1 and iterations < max_iter:
        # deflate converged trailing subdiagonals
        while m > 1 and negligible(m - 1):
            t[m - 1, m - 2] = 0.0
            t[m - 2, m - 1] = 0.0
            m -= 1
        if m <= 1:
            break
        # p is the start of the unreduced trailing block: the smallest
        # index such that t[p, p-1] is negligible (or p == 0)
        p = m - 1
        while p > 0 and not negligible(p):
            p -= 1
        block = t[p:m, p:m].copy()
        size = m - p
        mu = _wilkinson_shift(block) if shift else 0.0
        q, r = householder_qr(block - mu * np.eye(size), mode="full")
        block = r @ q + mu * np.eye(size)
        t[p:m, p:m] = 0.5 * (block + block.T)
        iterations += 1
    return np.sort(np.diag(t))


def _wilkinson_shift(t):
    """Wilkinson shift: the eigenvalue of the trailing 2x2 block that is
    closest to its bottom-right entry.

    For the block ``[[a, b], [b, d]]`` the eigenvalues are
    ``d - delta +- sqrt(delta^2 + b^2)`` with ``delta = (a - d) / 2``;
    the one nearer to ``d`` can be computed without cancellation as
    ``d - sign(delta) * b^2 / (|delta| + sqrt(delta^2 + b^2))``.
    """
    if t.shape[0] == 1:
        return float(t[0, 0])
    a = t[-2, -2]
    b = t[-2, -1]
    d = t[-1, -1]
    delta = (a - d) / 2.0
    return float(
        d
        - np.sign(delta) * b * b / (abs(delta) + np.sqrt(delta * delta + b * b))
    )


def eigh(a):
    """Eigendecomposition of a symmetric matrix.

    The pipeline mirrors the classical symmetric eigensolver: reduce to
    tridiagonal form with Householder reflectors, run shifted QR
    iteration for the eigenvalues, then recover one eigenvector per
    eigenvalue with inverse iteration. Eigenvalues come back sorted in
    ascending order, like ``numpy.linalg.eigvalsh``, with the matching
    eigenvector in the corresponding column.

    Limits: the matrix must be symmetric, and eigenvalues should be
    reasonably separated. Repeated eigenvalues are handled only insofar
    as inverse iteration still finds some vector in the eigenspace; the
    returned vectors are then not guaranteed to span it fully.

    Parameters
    ----------
    a : array_like
        Symmetric input matrix.

    Returns
    -------
    eigvals : numpy.ndarray
        Eigenvalues in ascending order.
    eigvecs : numpy.ndarray
        Orthonormal eigenvectors as columns.

    Raises
    ------
    ValueError
        If ``a`` is not symmetric.
    """
    a = _require_symmetric(a)
    n = a.shape[0]
    t, _ = tridiagonalize(a)
    eigvals = qr_algorithm(t, shift=True)
    eigvecs = np.empty((n, n))
    for i, lam in enumerate(eigvals):
        try:
            result = inverse_iteration(a, shift=lam, max_iter=100)
        except np.linalg.LinAlgError:
            # the shift landed exactly on the eigenvalue; nudge it
            nudge = 1e-8 * max(1.0, abs(lam))
            result = inverse_iteration(a, shift=lam + nudge, max_iter=100)
        eigvecs[:, i] = result.eigvec
    return eigvals, eigvecs
