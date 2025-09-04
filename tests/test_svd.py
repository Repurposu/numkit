import numpy as np
import pytest

from numkit.linalg import svd
from numkit.utils import hilbert


def test_svd_reconstructs_random_matrices():
    rng = np.random.default_rng(0)
    for shape in [(6, 4), (4, 4), (7, 2)]:
        a = rng.standard_normal(shape)
        u, s, vt = svd(a)
        np.testing.assert_allclose(u @ np.diag(s) @ vt, a, atol=1e-11)


def test_svd_reconstructs_hilbert():
    a = hilbert(5)
    u, s, vt = svd(a)
    np.testing.assert_allclose(u @ np.diag(s) @ vt, a, atol=1e-11)


def test_svd_singular_values_are_sorted_descending():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 4))
    _, s, _ = svd(a)
    assert np.all(np.diff(s) <= 0)


def test_svd_singular_values_are_nonnegative():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((5, 3))
    _, s, _ = svd(a)
    assert np.all(s >= 0)


def test_svd_of_rank_one_matrix():
    u0 = np.array([1.0, 2.0, 3.0])
    v0 = np.array([0.5, -1.0])
    a = np.outer(u0, v0)
    u, s, vt = svd(a)
    expected = np.linalg.norm(u0) * np.linalg.norm(v0)
    assert s[0] == pytest.approx(expected)
    assert s[1] == pytest.approx(0.0, abs=1e-12)


def test_svd_singular_values_match_numpy():
    rng = np.random.default_rng(3)
    for shape in [(6, 4), (5, 5), (8, 3)]:
        a = rng.standard_normal(shape)
        _, s, _ = svd(a)
        np.testing.assert_allclose(
            s, np.linalg.svd(a, compute_uv=False), rtol=1e-10
        )


def test_svd_singular_values_hilbert_match_numpy():
    a = hilbert(6)
    _, s, _ = svd(a)
    np.testing.assert_allclose(
        s, np.linalg.svd(a, compute_uv=False), rtol=1e-9
    )


def test_svd_u_and_v_orthonormal():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((6, 4))
    u, _, vt = svd(a)
    np.testing.assert_allclose(u.T @ u, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(vt @ vt.T, np.eye(4), atol=1e-10)


def test_svd_full_mode_shapes_tall():
    a = np.random.default_rng(5).standard_normal((7, 3))
    u, s, vt = svd(a, mode="full")
    assert u.shape == (7, 7)
    assert s.shape == (3,)
    assert vt.shape == (3, 3)
    np.testing.assert_allclose(u.T @ u, np.eye(7), atol=1e-11)
    np.testing.assert_allclose(
        u[:, :3] @ np.diag(s) @ vt, a, atol=1e-11
    )


def test_svd_full_mode_shapes_wide():
    a = np.random.default_rng(6).standard_normal((3, 7))
    u, s, vt = svd(a, mode="full")
    assert u.shape == (3, 3)
    assert s.shape == (3,)
    assert vt.shape == (7, 7)
    np.testing.assert_allclose(vt @ vt.T, np.eye(7), atol=1e-11)
    np.testing.assert_allclose(
        u @ np.diag(s) @ vt[:3, :], a, atol=1e-11
    )


def test_svd_full_mode_shapes_square():
    a = np.random.default_rng(7).standard_normal((4, 4))
    u, s, vt = svd(a, mode="full")
    assert u.shape == (4, 4)
    assert vt.shape == (4, 4)


def test_svd_reduced_is_default():
    a = np.random.default_rng(8).standard_normal((6, 2))
    u, s, vt = svd(a)
    assert u.shape == (6, 2)
    assert vt.shape == (2, 2)


def test_svd_invalid_mode():
    with pytest.raises(ValueError):
        svd(np.eye(2), mode="thin")
