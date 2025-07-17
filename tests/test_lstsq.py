import numpy as np
import pytest

from numkit.lstsq import lstsq_normal, lstsq_qr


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


def test_qr_lstsq_matches_numpy():
    rng = np.random.default_rng(3)
    for shape in [(8, 4), (10, 2), (6, 6)]:
        a = rng.standard_normal(shape)
        b = rng.standard_normal(shape[0])
        expected, *_ = np.linalg.lstsq(a, b, rcond=None)
        np.testing.assert_allclose(lstsq_qr(a, b), expected, atol=1e-10)


def test_qr_lstsq_on_vandermonde_system():
    # polynomial fitting through evenly spaced points is moderately
    # ill-conditioned; QR should still deliver full accuracy
    x = np.linspace(0.0, 1.0, 20)
    v = np.column_stack([x**k for k in range(5)])
    coeffs = np.array([0.5, -1.0, 2.0, 0.0, 3.0])
    b = v @ coeffs
    np.testing.assert_allclose(lstsq_qr(v, b), coeffs, atol=1e-9)


def test_qr_lstsq_rank_deficient_raises():
    a = np.column_stack([np.ones(4), 2.0 * np.ones(4)])
    with pytest.raises(np.linalg.LinAlgError):
        lstsq_qr(a, np.ones(4))


def test_qr_lstsq_shape_errors():
    with pytest.raises(ValueError):
        lstsq_qr(np.ones((2, 3)), np.ones(2))
