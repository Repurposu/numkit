import numpy as np
import pytest

from numkit.linalg import back_substitution, forward_substitution


def _random_lower(n, rng):
    l = np.tril(rng.standard_normal((n, n)))
    np.fill_diagonal(l, 1.0 + np.abs(np.diag(l)))
    return l


def _random_upper(n, rng):
    u = np.triu(rng.standard_normal((n, n)))
    np.fill_diagonal(u, 1.0 + np.abs(np.diag(u)))
    return u


def test_forward_substitution_matches_numpy():
    rng = np.random.default_rng(10)
    for n in range(1, 8):
        l = _random_lower(n, rng)
        b = rng.standard_normal(n)
        np.testing.assert_allclose(
            forward_substitution(l, b), np.linalg.solve(l, b), atol=1e-12
        )


def test_back_substitution_matches_numpy():
    rng = np.random.default_rng(11)
    for n in range(1, 8):
        u = _random_upper(n, rng)
        b = rng.standard_normal(n)
        np.testing.assert_allclose(
            back_substitution(u, b), np.linalg.solve(u, b), atol=1e-12
        )


def test_substitution_with_unit_diagonal():
    l = np.array([[1.0, 0.0], [2.0, 1.0]])
    np.testing.assert_allclose(
        forward_substitution(l, [1.0, 5.0]), [1.0, 3.0]
    )


def test_substitution_shape_errors():
    with pytest.raises(ValueError):
        forward_substitution(np.eye(3), np.ones(2))
    with pytest.raises(ValueError):
        back_substitution(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError):
        back_substitution(np.eye(2), np.eye(2))
