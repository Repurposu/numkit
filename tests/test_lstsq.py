import numpy as np
import pytest

from numkit.lstsq import lstsq_normal


def test_normal_equations_recover_exact_system():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 3))
    x_true = np.array([1.0, -2.0, 0.5])
    b = a @ x_true
    np.testing.assert_allclose(lstsq_normal(a, b), x_true, atol=1e-10)


def test_normal_equations_residual_is_orthogonal_to_columns():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((10, 3))
    b = rng.standard_normal(10)
    x = lstsq_normal(a, b)
    # optimality condition: A^T (b - A x) == 0
    np.testing.assert_allclose(a.T @ (b - a @ x), np.zeros(3), atol=1e-10)


def test_normal_equations_matches_numpy():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((8, 4))
    b = rng.standard_normal(8)
    expected, *_ = np.linalg.lstsq(a, b, rcond=None)
    np.testing.assert_allclose(lstsq_normal(a, b), expected, atol=1e-10)


def test_normal_equations_shape_errors():
    with pytest.raises(ValueError):
        lstsq_normal(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError):
        lstsq_normal(np.ones((4, 2)), np.ones(3))


def test_normal_equations_rank_deficient_raises():
    a = np.column_stack([np.ones(4), 2.0 * np.ones(4)])
    with pytest.raises(np.linalg.LinAlgError):
        lstsq_normal(a, np.ones(4))
