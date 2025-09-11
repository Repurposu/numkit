import numpy as np
import pytest

from numkit.linalg import pinv
from numkit.utils import hilbert


def test_pinv_of_square_invertible_matches_inverse():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 4)) + 4.0 * np.eye(4)
    np.testing.assert_allclose(pinv(a), np.linalg.inv(a), atol=1e-10)


def test_pinv_matches_numpy_pinv():
    rng = np.random.default_rng(1)
    for shape in [(6, 3), (3, 6), (4, 4)]:
        a = rng.standard_normal(shape)
        np.testing.assert_allclose(pinv(a), np.linalg.pinv(a), atol=1e-10)


def test_pinv_penrose_conditions_rank_deficient():
    # A A^+ A == A and A^+ A A^+ == A^+ must hold even when A is singular
    rng = np.random.default_rng(2)
    base = rng.standard_normal((5, 2))
    a = base @ rng.standard_normal((2, 4))  # rank at most 2
    p = pinv(a)
    np.testing.assert_allclose(a @ p @ a, a, atol=1e-9)
    np.testing.assert_allclose(p @ a @ p, p, atol=1e-9)


def test_pinv_of_zero_matrix():
    p = pinv(np.zeros((3, 2)))
    np.testing.assert_allclose(p, np.zeros((2, 3)))


def test_pinv_gives_minimum_norm_solution():
    # underdetermined system: x = A^+ b has the smallest norm among
    # all exact solutions
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = np.array([7.0, 8.0])
    x = pinv(a) @ b
    np.testing.assert_allclose(a @ x, b, atol=1e-10)
    # compare against another exact solution
    x2 = x + np.array([1.0, -2.0, 1.0])  # in null(A)
    assert np.linalg.norm(a @ x2 - b) < 1e-10
    assert np.linalg.norm(x) < np.linalg.norm(x2)
