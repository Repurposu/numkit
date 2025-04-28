import numpy as np
import pytest

from numkit.linalg import cholesky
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
