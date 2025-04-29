import numpy as np
import pytest

from numkit.linalg import cholesky, cholesky_solve, log_determinant_spd
from numkit.utils import hilbert, random_spd


def test_cholesky_reconstructs_random_spd():
    for n in range(1, 8):
        a = random_spd(n, rng=n)
        l = cholesky(a)
        np.testing.assert_allclose(l @ l.T, a, atol=1e-12)


def test_cholesky_reconstructs_hilbert():
    a = hilbert(5)
    l = cholesky(a)
    np.testing.assert_allclose(l @ l.T, a, atol=1e-12)


def test_cholesky_matches_numpy():
    a = random_spd(6, rng=4)
    np.testing.assert_allclose(
        cholesky(a), np.linalg.cholesky(a), atol=1e-12
    )


def test_cholesky_factor_is_lower_triangular():
    a = random_spd(5, rng=5)
    l = cholesky(a)
    np.testing.assert_allclose(np.triu(l, k=1), np.zeros((5, 5)))
    assert np.all(np.diag(l) > 0)


def test_cholesky_1x1():
    np.testing.assert_allclose(cholesky([[9.0]]), [[3.0]])


def test_cholesky_indefinite_raises():
    # eigenvalues -1 and 3
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        cholesky(a)


def test_cholesky_negative_diagonal_raises():
    with pytest.raises(np.linalg.LinAlgError):
        cholesky(np.diag([-1.0, 2.0]))


def test_cholesky_zero_matrix_raises():
    with pytest.raises(np.linalg.LinAlgError):
        cholesky(np.zeros((3, 3)))


def test_cholesky_positive_semidefinite_raises():
    # rank one: eigenvalues 0 and 2
    a = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        cholesky(a)


def test_cholesky_nonsymmetric_raises_value_error():
    a = np.array([[2.0, 1.0], [3.0, 2.0]])
    with pytest.raises(ValueError, match="symmetric"):
        cholesky(a)


def test_cholesky_solve_matches_numpy():
    for n in range(1, 8):
        a = random_spd(n, rng=10 + n)
        b = np.random.default_rng(100 + n).standard_normal(n)
        l = cholesky(a)
        np.testing.assert_allclose(
            cholesky_solve(l, b), np.linalg.solve(a, b), atol=1e-10
        )


def test_cholesky_solve_residual_small():
    a = hilbert(5)
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x = cholesky_solve(cholesky(a), b)
    assert np.linalg.norm(a @ x - b) <= 1e-8 * np.linalg.norm(b)


def test_cholesky_solve_shape_errors():
    l = cholesky(random_spd(3, rng=0))
    with pytest.raises(ValueError):
        cholesky_solve(l, np.ones(4))


def test_log_determinant_matches_numpy_slogdet():
    for n in range(1, 8):
        a = random_spd(n, rng=20 + n)
        sign, logdet = np.linalg.slogdet(a)
        assert sign == 1.0
        assert log_determinant_spd(a) == pytest.approx(logdet, rel=1e-10)


def test_log_determinant_of_identity():
    assert log_determinant_spd(np.eye(4)) == pytest.approx(0.0)


def test_log_determinant_of_diagonal():
    a = np.diag([1.0, 2.0, 4.0])
    assert log_determinant_spd(a) == pytest.approx(np.log(8.0))
