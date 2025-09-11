"""Singular value decomposition by one-sided Jacobi rotations.

The one-sided Jacobi method is the most readable route to the SVD: apply
Givens rotations on the *right* until the columns of the working matrix
are pairwise orthogonal. At that point the column norms are the singular
values and the normalized columns are the left singular vectors, while
the accumulated rotations give the right singular vectors. It converges
for any matrix and is very accurate, at the price of an iterative sweep
structure rather than a fixed ``O(m n^2)`` count.
"""

import numpy as np

from ..utils import as_float_array

__all__ = ["pinv", "svd"]


def svd(a, mode="reduced", tol=1e-12, max_sweeps=30):
    """Singular value decomposition ``A = U S V^T``.

    Singular values are returned in descending order. For a rank
    deficient matrix the trailing singular values are (near) zero and the
    corresponding columns of ``U`` are completed to unit length without
    any uniqueness guarantee; they carry no information about ``A``.

    Parameters
    ----------
    a : array_like
        Input matrix of shape ``(m, n)``.
    mode : {"reduced", "full"}, optional
        In ``"reduced"`` mode (default) ``U`` is ``(m, k)`` and ``V^T``
        is ``(k, n)`` with ``k = min(m, n)``. In ``"full"`` mode ``U``
        and ``V`` are completed to square orthogonal matrices; the extra
        columns span the orthogonal complements of the column and row
        spaces.
    tol : float, optional
        Columns are considered orthogonal when their inner product is at
        most ``tol`` times the product of their norms.
    max_sweeps : int, optional
        Maximum number of sweeps over all column pairs.

    Returns
    -------
    u : numpy.ndarray
        Left singular vectors as columns, shape ``(m, k)`` with
        ``k = min(m, n)``.
    s : numpy.ndarray
        Singular values in descending order, length ``k``.
    vt : numpy.ndarray
        Right singular vectors as rows, shape ``(k, n)``.
    """
    if mode not in ("reduced", "full"):
        raise ValueError(f"unknown mode {mode!r}")
    a = as_float_array(a, name="A")
    m, n = a.shape
    if m < n:
        # work on the transpose so the working matrix is tall; the roles
        # of U and V swap back at the end
        u2, s, v2 = _svd_tall(a.T, tol, max_sweeps)
        u, vt = v2.T, u2.T
    else:
        u, s, vt = _svd_tall(a, tol, max_sweeps)
    if mode == "full":
        u = _complete_orthonormal(u)
        vt = _complete_orthonormal(vt.T).T
    return u, s, vt


def _complete_orthonormal(w):
    """Complete orthonormal columns to a full orthogonal matrix.

    The completion is a Householder QR factorization of ``w`` with the
    signs of the ``R`` diagonal cancelled, so the first ``w.shape[1]``
    columns of the result equal ``w`` exactly.
    """
    from .qr import householder_qr

    q, r = householder_qr(w, mode="full")
    k = w.shape[1]
    signs = np.sign(np.diag(r[:k, :k]))
    signs[signs == 0.0] = 1.0
    q[:, :k] *= signs
    return q


def _svd_tall(a, tol, max_sweeps):
    """One-sided Jacobi SVD for a matrix with at least as many rows as
    columns."""
    m, n = a.shape
    work = a.copy()
    v = np.eye(n)
    for _sweep in range(max_sweeps):
        off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                col_p = work[:, p]
                col_q = work[:, q]
                alpha = float(col_p @ col_p)
                beta = float(col_q @ col_q)
                gamma = float(col_p @ col_q)
                if abs(gamma) <= tol * np.sqrt(alpha * beta):
                    continue
                off = max(off, abs(gamma))
                zeta = (beta - alpha) / (2.0 * gamma)
                t_rot = np.sign(zeta) / (
                    abs(zeta) + np.sqrt(1.0 + zeta * zeta)
                )
                if zeta == 0.0:
                    t_rot = 1.0
                c = 1.0 / np.sqrt(1.0 + t_rot * t_rot)
                s_rot = t_rot * c
                work[:, [p, q]] = np.column_stack(
                    [
                        c * col_p - s_rot * col_q,
                        s_rot * col_p + c * col_q,
                    ]
                )
                v[:, [p, q]] = np.column_stack(
                    [
                        c * v[:, p] - s_rot * v[:, q],
                        s_rot * v[:, p] + c * v[:, q],
                    ]
                )
        if off == 0.0:
            break
    norms = np.linalg.norm(work, axis=0)
    order = np.argsort(norms)[::-1]
    s = norms[order]
    u = np.zeros((m, n))
    for j in range(n):
        if s[j] > 0.0:
            u[:, j] = work[:, order[j]] / s[j]
        else:
            u[:, j] = 0.0
    return u, s, v[:, order].T


def pinv(a, tol=None):
    """Moore-Penrose pseudoinverse computed from the SVD.

    Inverting every nonzero singular value of ``A = U S V^T`` gives
    ``A^+ = V S^+ U^T``. Singular values at or below ``tol`` are treated
    as zero, which makes the pseudoinverse meaningful for rank deficient
    matrices too: ``A^+ b`` is then the minimum-norm least squares
    solution of ``A x = b``.

    Parameters
    ----------
    a : array_like
        Input matrix of shape ``(m, n)``.
    tol : float, optional
        Cutoff for singular values. Defaults to
        ``max(m, n) * eps * sigma_max``.

    Returns
    -------
    numpy.ndarray
        The pseudoinverse, shape ``(n, m)``.
    """
    a = as_float_array(a, name="A")
    m, n = a.shape
    u, s, vt = svd(a)
    if tol is None:
        tol = max(m, n) * np.finfo(float).eps * float(s[0]) if s.size else 0.0
    s_inv = np.where(s > tol, 1.0 / np.maximum(s, 1e-300), 0.0)
    return (vt.T * s_inv) @ u.T
