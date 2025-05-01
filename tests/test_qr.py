import numpy as np
import pytest

from numkit.linalg import gram_schmidt
from numkit.utils import hilbert


def test_cgs_orthonormality_random():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 4))
    q, r = gram_schmidt(a)
    np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12)


def test_cgs_reconstruction():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 4))
    q, r = gram_schmidt(a)
    np.testing.assert_allclose(q @ r, a, atol=1e-12)


def test_cgs_r_is_upper_triangular():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((5, 3))
    _, r = gram_schmidt(a)
    np.testing.assert_allclose(np.tril(r, k=-1), np.zeros((3, 3)))


def test_cgs_known_example():
    a = np.array([[1.0, 1.0], [1.0, 0.0]])
    q, r = gram_schmidt(a)
    s = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(np.abs(q), [[s, s], [s, s]], atol=1e-12)
    np.testing.assert_allclose(q @ r, a, atol=1e-12)


def test_cgs_square_matrix():
    a = hilbert(4)
    q, r = gram_schmidt(a)
    np.testing.assert_allclose(q @ r, a, atol=1e-10)


def test_cgs_rejects_wide_matrix():
    with pytest.raises(ValueError):
        gram_schmidt(np.ones((2, 3)))


def test_cgs_rejects_dependent_columns():
    a = np.column_stack([np.ones(3), 2.0 * np.ones(3)])
    with pytest.raises(np.linalg.LinAlgError):
        gram_schmidt(a)
