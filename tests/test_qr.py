import numpy as np
import pytest

from numkit.linalg import gram_schmidt, householder_qr, qr_solve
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


def test_mgs_reconstruction():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((7, 4))
    q, r = gram_schmidt(a, method="modified")
    np.testing.assert_allclose(q @ r, a, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12)


def test_mgs_keeps_hilbert_more_orthogonal_than_cgs():
    # Hilbert matrices are badly conditioned, which is exactly where the
    # two Gram-Schmidt variants diverge in floating point.
    a = hilbert(6)
    q_cgs, _ = gram_schmidt(a, method="classical")
    q_mgs, _ = gram_schmidt(a, method="modified")
    err_cgs = np.linalg.norm(q_cgs.T @ q_cgs - np.eye(6))
    err_mgs = np.linalg.norm(q_mgs.T @ q_mgs - np.eye(6))
    assert err_mgs < err_cgs
    assert err_mgs < 1e-8


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        gram_schmidt(np.eye(2), method="nope")


def test_householder_reconstruction_random():
    rng = np.random.default_rng(4)
    for shape in [(6, 4), (5, 5), (8, 2)]:
        a = rng.standard_normal(shape)
        q, r = householder_qr(a, mode="full")
        np.testing.assert_allclose(q @ r, a, atol=1e-12)


def test_householder_q_is_orthogonal():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((7, 3))
    q, _ = householder_qr(a, mode="full")
    np.testing.assert_allclose(q.T @ q, np.eye(7), atol=1e-12)
    np.testing.assert_allclose(q @ q.T, np.eye(7), atol=1e-12)


def test_householder_r_structure():
    rng = np.random.default_rng(6)
    a = rng.standard_normal((6, 4))
    _, r = householder_qr(a, mode="full")
    assert r.shape == (6, 4)
    np.testing.assert_allclose(np.tril(r, k=-1), np.zeros((6, 4)))


def test_householder_hilbert():
    a = hilbert(5)
    q, r = householder_qr(a, mode="full")
    np.testing.assert_allclose(q @ r, a, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(5), atol=1e-12)


def test_householder_rejects_wide():
    with pytest.raises(ValueError):
        householder_qr(np.ones((2, 3)))


def test_householder_reduced_shapes():
    a = np.random.default_rng(7).standard_normal((9, 4))
    q, r = householder_qr(a)  # default is reduced
    assert q.shape == (9, 4)
    assert r.shape == (4, 4)
    np.testing.assert_allclose(q @ r, a, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12)


def test_householder_full_shapes():
    a = np.random.default_rng(8).standard_normal((9, 4))
    q, r = householder_qr(a, mode="full")
    assert q.shape == (9, 9)
    assert r.shape == (9, 4)


def test_householder_square_same_shapes_both_modes():
    a = np.random.default_rng(9).standard_normal((4, 4))
    q_red, r_red = householder_qr(a)
    q_full, r_full = householder_qr(a, mode="full")
    assert q_red.shape == q_full.shape == (4, 4)
    assert r_red.shape == r_full.shape == (4, 4)


def test_householder_invalid_mode():
    with pytest.raises(ValueError):
        householder_qr(np.eye(2), mode="thin")

def test_qr_solve_matches_numpy():
    rng = np.random.default_rng(20)
    for n in range(1, 8):
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)
        np.testing.assert_allclose(
            qr_solve(a, b), np.linalg.solve(a, b), atol=1e-10
        )


def test_qr_solve_hilbert():
    a = hilbert(4)
    b = np.array([1.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(qr_solve(a, b), np.linalg.solve(a, b), rtol=1e-8)


def test_qr_solve_known_system():
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(qr_solve(a, [2.0, 1.0]), [1.0, 1.0])


def test_qr_solve_shape_errors():
    with pytest.raises(ValueError):
        qr_solve(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError):
        qr_solve(np.eye(3), np.ones(2))


def test_qr_solve_singular_raises():
    with pytest.raises(np.linalg.LinAlgError):
        qr_solve(np.array([[1.0, 2.0], [2.0, 4.0]]), np.ones(2))
