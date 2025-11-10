"""Edge cases: 1x1 systems through every algorithm.

Size one is where loop bounds, empty slices and degenerate factorizations
meet; it is worth exercising all of it explicitly.
"""

import numpy as np
import pytest

from numkit.linalg import (
    cholesky,
    determinant,
    eigh,
    inverse,
    lu_decompose,
    pinv,
    qr_solve,
    solve,
    svd,
)
from numkit.lstsq import lstsq_qr
from numkit.solvers import conjugate_gradient, gauss_seidel, jacobi


def test_lu_1x1():
    p, l, u = lu_decompose([[4.0]])
    np.testing.assert_allclose(p @ [[4.0]], l @ u)


def test_solve_1x1():
    np.testing.assert_allclose(solve([[4.0]], [8.0]), [2.0])


def test_determinant_1x1():
    assert determinant([[-3.0]]) == pytest.approx(-3.0)


def test_inverse_1x1():
    np.testing.assert_allclose(inverse([[2.0]]), [[0.5]])


def test_cholesky_1x1():
    np.testing.assert_allclose(cholesky([[9.0]]), [[3.0]])


def test_qr_solve_1x1():
    np.testing.assert_allclose(qr_solve([[5.0]], [10.0]), [2.0])


def test_eigh_1x1():
    eigvals, eigvecs = eigh([[7.0]])
    np.testing.assert_allclose(eigvals, [7.0])
    np.testing.assert_allclose(np.abs(eigvecs), [[1.0]])


def test_svd_1x1():
    u, s, vt = svd([[-2.0]])
    assert s[0] == pytest.approx(2.0)
    np.testing.assert_allclose(u @ np.diag(s) @ vt, [[-2.0]])


def test_pinv_1x1():
    np.testing.assert_allclose(pinv([[4.0]]), [[0.25]])


def test_lstsq_1x1():
    result = lstsq_qr([[2.0]], [6.0])
    np.testing.assert_allclose(result.x, [3.0])


def test_stationary_solvers_1x1():
    for solver in (jacobi, gauss_seidel):
        result = solver([[2.0]], [4.0])
        assert result.converged
        np.testing.assert_allclose(result.x, [2.0])


def test_cg_1x1():
    result = conjugate_gradient([[2.0]], [4.0])
    assert result.converged
    np.testing.assert_allclose(result.x, [2.0])
