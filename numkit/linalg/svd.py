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

__all__ = ["svd"]


def svd(a, tol=1e-12, max_sweeps=30):
    """Singular value decomposition ``A = U S V^T``.

    Singular values are returned in descending order. For a rank
    deficient matrix the trailing singular values are (near) zero and the
    corresponding columns of ``U`` are completed to unit length without
    any uniqueness guarantee; they carry no information about ``A``.

    Parameters
    ----------
    a : array_like
        Input matrix of shape ``(m, n)``.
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
    a = as_float_array(a, name="A")
    m, n = a.shape
    if m < n:
        # work on the transpose so the working matrix is tall; the roles
        # of U and V swap back at the end
        u2, s, v2 = _svd_tall(a.T, tol, max_sweeps)
        return v2.T, s, u2.T
    return _svd_tall(a, tol, max_sweeps)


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
