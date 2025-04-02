import numpy as np
import pytest

from numkit.linalg import lu_decompose
from numkit.utils import hilbert


def test_lu_factorization_identity_random():
    rng = np.random.default_rng(0)
    for n in range(1, 9):
        a = rng.standard_normal((n, n))
        p, l, u = lu_decompose(a)
        np.testing.assert_allclose(p @ a, l @ u, atol=1e-12)


def test_lu_factorization_identity_hilbert():
    a = hilbert(6)
    p, l, u = lu_decompose(a)
    np.testing.assert_allclose(p @ a, l @ u, atol=1e-12)


def test_l_is_unit_lower_triangular():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 5))
    _, l, _ = lu_decompose(a)
    np.testing.assert_allclose(np.diag(l), np.ones(5))
    np.testing.assert_allclose(np.triu(l, k=1), np.zeros((5, 5)))


def test_u_is_upper_triangular():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((5, 5))
    _, _, u = lu_decompose(a)
    np.testing.assert_allclose(np.tril(u, k=-1), np.zeros((5, 5)))


def test_p_is_a_permutation():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((4, 4))
    p, _, _ = lu_decompose(a)
    # each row and column has exactly one 1
    np.testing.assert_allclose(p.sum(axis=0), np.ones(4))
    np.testing.assert_allclose(p.sum(axis=1), np.ones(4))


def test_lu_pivots_when_needed():
    # the (0, 0) entry is zero, so elimination must swap rows
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    p, l, u = lu_decompose(a)
    np.testing.assert_allclose(p @ a, l @ u)
    assert not np.allclose(p, np.eye(2))


def test_lu_rejects_rectangular():
    with pytest.raises(ValueError):
        lu_decompose(np.ones((2, 3)))
