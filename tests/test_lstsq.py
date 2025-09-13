import numpy as np
import pytest

from numkit.lstsq import lstsq_normal, lstsq_qr, lstsq_svd, polyfit


def test_normal_equations_recover_exact_system():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 3))
    x_true = np.array([1.0, -2.0, 0.5])
    b = a @ x_true
    np.testing.assert_allclose(lstsq_normal(a, b).x, x_true, atol=1e-10)


def test_normal_equations_residual_is_orthogonal_to_columns():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((10, 3))
    b = rng.standard_normal(10)
    x = lstsq_normal(a, b).x
    # optimality condition: A^T (b - A x) == 0
    np.testing.assert_allclose(a.T @ (b - a @ x), np.zeros(3), atol=1e-10)


def test_normal_equations_matches_numpy():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((8, 4))
    b = rng.standard_normal(8)
    expected, *_ = np.linalg.lstsq(a, b, rcond=None)
    np.testing.assert_allclose(lstsq_normal(a, b).x, expected, atol=1e-10)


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
        np.testing.assert_allclose(lstsq_qr(a, b).x, expected, atol=1e-10)


def test_qr_lstsq_on_vandermonde_system():
    # polynomial fitting through evenly spaced points is moderately
    # ill-conditioned; QR should still deliver full accuracy
    x = np.linspace(0.0, 1.0, 20)
    v = np.column_stack([x**k for k in range(5)])
    coeffs = np.array([0.5, -1.0, 2.0, 0.0, 3.0])
    b = v @ coeffs
    np.testing.assert_allclose(lstsq_qr(v, b).x, coeffs, atol=1e-9)


def test_qr_lstsq_rank_deficient_raises():
    a = np.column_stack([np.ones(4), 2.0 * np.ones(4)])
    with pytest.raises(np.linalg.LinAlgError):
        lstsq_qr(a, np.ones(4))


def test_qr_lstsq_shape_errors():
    with pytest.raises(ValueError):
        lstsq_qr(np.ones((2, 3)), np.ones(2))


def test_polyfit_recovers_exact_quadratic():
    x = np.linspace(-1.0, 1.0, 25)
    y = 1.0 + 2.0 * x - 3.0 * x**2
    coeffs = polyfit(x, y, 2).x
    np.testing.assert_allclose(coeffs, [1.0, 2.0, -3.0], atol=1e-9)


def test_polyfit_handles_noise():
    rng = np.random.default_rng(4)
    x = np.linspace(0.0, 2.0, 50)
    y = -0.5 + x + 0.25 * x**2 + 0.02 * rng.standard_normal(50)
    coeffs = polyfit(x, y, 2).x
    np.testing.assert_allclose(coeffs, [-0.5, 1.0, 0.25], atol=0.05)


def test_polyfit_linear():
    x = np.arange(10.0)
    y = 3.0 * x - 1.0
    coeffs = polyfit(x, y, 1).x
    np.testing.assert_allclose(coeffs, [-1.0, 3.0], atol=1e-10)


def test_polyfit_input_errors():
    with pytest.raises(ValueError):
        polyfit([1.0, 2.0], [1.0], 1)
    with pytest.raises(ValueError):
        polyfit([1.0, 2.0], [1.0, 2.0], -1)
    with pytest.raises(ValueError):
        polyfit([1.0, 2.0], [1.0, 2.0], 2)


def test_svd_lstsq_matches_numpy_full_rank():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((8, 4))
    b = rng.standard_normal(8)
    expected, *_ = np.linalg.lstsq(a, b, rcond=None)
    result = lstsq_svd(a, b)
    np.testing.assert_allclose(result.x, expected, atol=1e-9)
    assert result.rank == 4


def test_svd_lstsq_handles_rank_deficiency():
    # third column is the sum of the first two
    rng = np.random.default_rng(6)
    base = rng.standard_normal((6, 2))
    a = np.column_stack([base, base[:, 0] + base[:, 1]])
    b = rng.standard_normal(6)
    result = lstsq_svd(a, b)
    assert result.rank == 2
    # still a minimizer: residual is orthogonal to the column space
    np.testing.assert_allclose(
        a.T @ (b - a @ result.x), np.zeros(3), atol=1e-9
    )
    # and among minimizers it has the smallest norm: compare with numpy
    expected, *_ = np.linalg.lstsq(a, b, rcond=None)
    assert np.linalg.norm(result.x) <= np.linalg.norm(expected) + 1e-9


def test_svd_lstsq_exact_system():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((5, 3))
    x_true = np.array([1.0, -1.0, 2.0])
    result = lstsq_svd(a, a @ x_true)
    np.testing.assert_allclose(result.x, x_true, atol=1e-9)
