import numpy as np
import pytest

from numkit.solvers import gauss_seidel, jacobi
from numkit.utils import tridiag


def dominant_tridiag(n=10):
    return tridiag(-1.0, np.full(n, 4.0), -1.0)


def test_jacobi_converges_on_diagonally_dominant_system():
    a = dominant_tridiag()
    b = np.ones(10)
    result = jacobi(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-8)


def test_jacobi_max_iter_respected():
    # iteration matrix has spectral radius 2, so this diverges
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    result = jacobi(a, np.ones(2), max_iter=25)
    assert not result.converged
    assert result.iterations == 25


def test_jacobi_zero_diagonal_raises():
    with pytest.raises(ValueError, match="diagonal"):
        jacobi(np.array([[0.0, 1.0], [1.0, 0.0]]), np.ones(2))


def test_jacobi_shape_errors():
    with pytest.raises(ValueError):
        jacobi(np.eye(3), np.ones(2))
    with pytest.raises(ValueError):
        jacobi(np.ones((2, 3)), np.ones(2))


def test_gauss_seidel_converges_on_diagonally_dominant_system():
    a = dominant_tridiag()
    b = np.ones(10)
    result = gauss_seidel(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-8)


def test_gauss_seidel_faster_than_jacobi():
    # for this model problem the Gauss-Seidel iteration matrix is the
    # square of the Jacobi one, so it needs about half the sweeps
    a = dominant_tridiag(20)
    b = np.ones(20)
    rj = jacobi(a, b, tol=1e-8)
    rgs = gauss_seidel(a, b, tol=1e-8)
    assert rj.converged and rgs.converged
    assert rgs.iterations < rj.iterations


def test_gauss_seidel_diverges_when_not_dominant():
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    result = gauss_seidel(a, np.ones(2), max_iter=25)
    assert not result.converged


def test_gauss_seidel_zero_diagonal_raises():
    with pytest.raises(ValueError, match="diagonal"):
        gauss_seidel(np.array([[0.0, 1.0], [1.0, 0.0]]), np.ones(2))
