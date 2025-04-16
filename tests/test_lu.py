import numpy as np
import pytest

from numkit.linalg import (determinant, inverse, lu_decompose,
                             lu_solve, solve)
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


def test_lu_solve_matches_numpy():
    rng = np.random.default_rng(4)
    for n in range(1, 9):
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)
        p, l, u = lu_decompose(a)
        np.testing.assert_allclose(
            lu_solve(p, l, u, b), np.linalg.solve(a, b), atol=1e-10
        )


def test_solve_matches_numpy_on_hilbert():
    a = hilbert(5)
    b = np.arange(1.0, 6.0)
    np.testing.assert_allclose(solve(a, b), np.linalg.solve(a, b), rtol=1e-8)


def test_solve_small_known_system():
    a = np.array([[2.0, 1.0], [1.0, 3.0]])
    b = np.array([3.0, 4.0])
    np.testing.assert_allclose(solve(a, b), [1.0, 1.0])


def test_solve_shape_errors():
    with pytest.raises(ValueError):
        solve(np.eye(3), np.ones(2))
    with pytest.raises(ValueError):
        solve(np.ones((2, 3)), np.ones(2))

def test_determinant_known_values():
    a = np.array([[2.0, 1.0], [1.0, 3.0]])
    assert determinant(a) == pytest.approx(5.0)
    b = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert determinant(b) == pytest.approx(-2.0)


def test_determinant_of_identity():
    assert determinant(np.eye(6)) == pytest.approx(1.0)


def test_determinant_matches_numpy():
    rng = np.random.default_rng(5)
    for n in range(1, 8):
        a = rng.standard_normal((n, n))
        assert determinant(a) == pytest.approx(
            np.linalg.det(a), rel=1e-9, abs=1e-12
        )


def test_determinant_is_multiplicative():
    rng = np.random.default_rng(6)
    a = rng.standard_normal((4, 4))
    b = rng.standard_normal((4, 4))
    assert determinant(a @ b) == pytest.approx(
        determinant(a) * determinant(b), rel=1e-9
    )


def test_determinant_flips_sign_with_row_swap():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((4, 4))
    swapped = a.copy()
    swapped[[0, 2]] = swapped[[2, 0]]
    assert determinant(swapped) == pytest.approx(-determinant(a), rel=1e-12)


def test_inverse_round_trip():
    rng = np.random.default_rng(8)
    a = rng.standard_normal((5, 5)) + 5 * np.eye(5)
    ainv = inverse(a)
    np.testing.assert_allclose(a @ ainv, np.eye(5), atol=1e-10)
    np.testing.assert_allclose(ainv @ a, np.eye(5), atol=1e-10)


def test_inverse_matches_numpy():
    rng = np.random.default_rng(9)
    a = rng.standard_normal((4, 4)) + 4 * np.eye(4)
    np.testing.assert_allclose(inverse(a), np.linalg.inv(a), atol=1e-10)


def test_inverse_of_diagonal():
    a = np.diag([2.0, 4.0, 8.0])
    np.testing.assert_allclose(inverse(a), np.diag([0.5, 0.25, 0.125]))


def test_singular_matrix_raises_in_decompose():
    with pytest.raises(np.linalg.LinAlgError):
        lu_decompose(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_zero_matrix_raises():
    with pytest.raises(np.linalg.LinAlgError):
        lu_decompose(np.zeros((3, 3)))


def test_singular_3x3_raises():
    a = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    )
    with pytest.raises(np.linalg.LinAlgError):
        lu_decompose(a)


def test_singular_raises_through_solve_det_inverse():
    a = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(np.linalg.LinAlgError):
        solve(a, np.ones(2))
    with pytest.raises(np.linalg.LinAlgError):
        determinant(a)
    with pytest.raises(np.linalg.LinAlgError):
        inverse(a)


def test_singular_1x1_raises():
    with pytest.raises(np.linalg.LinAlgError):
        lu_decompose(np.array([[0.0]]))
