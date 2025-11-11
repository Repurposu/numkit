import numpy as np
import pytest

from numkit.analysis import cond, rank
from numkit.utils import hilbert


def test_cond_of_identity_is_one():
    assert cond(np.eye(5)) == pytest.approx(1.0)


def test_cond_of_rotation_is_one():
    theta = 0.7
    q = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    assert cond(q) == pytest.approx(1.0)


def test_cond_of_hilbert_grows_with_size():
    values = [cond(hilbert(n)) for n in range(2, 7)]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))


def test_cond_of_hilbert_2_known_value():
    # cond_2 of the 2x2 Hilbert matrix is about 19.28.
    assert cond(hilbert(2)) == pytest.approx(19.2814, rel=1e-3)


def test_cond_singular_is_inf():
    a = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert cond(a) == np.inf
    assert cond(a, "fro") == np.inf


def test_cond_tiny_but_nonzero_smallest_singular_value():
    # mathematically singular, but the smallest singular value is a tiny
    # positive float; cond must still report infinity
    a = np.diag([1.0, 1e-18])
    assert cond(a) == np.inf


def test_cond_ill_conditioned_but_finite():
    a = np.diag([1.0, 1e-12])
    assert cond(a) == pytest.approx(1e12, rel=1e-6)


def test_cond_rectangular():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((6, 3))
    expected = np.linalg.cond(a, 2)
    np.testing.assert_allclose(cond(a), expected)


def test_cond_frobenius_variant():
    h = hilbert(4)
    s = np.linalg.svd(h, compute_uv=False)
    expected = np.sqrt(np.sum(s**2)) * np.sqrt(np.sum(1.0 / s**2))
    np.testing.assert_allclose(cond(h, "fro"), expected)


def test_cond_rejects_unknown_norm():
    with pytest.raises(ValueError):
        cond(np.eye(2), p=1)


def test_rank_full_column_rank():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((5, 3))
    assert rank(a) == 3


def test_rank_full_square():
    assert rank(hilbert(4)) == 4


def test_rank_deficient_by_construction():
    rng = np.random.default_rng(6)
    base = rng.standard_normal((6, 2))
    third = 2.0 * base[:, 0] - base[:, 1]
    a = np.column_stack([base, third])
    assert rank(a) == 2


def test_rank_of_zero_matrix():
    assert rank(np.zeros((3, 4))) == 0


def test_rank_custom_tol():
    a = np.diag([1.0, 1e-12])
    assert rank(a) == 2
    assert rank(a, tol=1e-8) == 1


def test_cond_cross_check_against_numpy():
    rng = np.random.default_rng(21)
    for _ in range(10):
        n = rng.integers(2, 7)
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        np.testing.assert_allclose(cond(a), np.linalg.cond(a, 2), rtol=1e-9)


def test_cond_fro_cross_check_against_numpy():
    rng = np.random.default_rng(22)
    for _ in range(10):
        n = rng.integers(2, 7)
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        np.testing.assert_allclose(
            cond(a, "fro"), np.linalg.cond(a, "fro"), rtol=1e-9
        )


def test_rank_cross_check_against_numpy():
    rng = np.random.default_rng(23)
    for _ in range(10):
        shape = (int(rng.integers(2, 7)), int(rng.integers(2, 7)))
        a = rng.standard_normal(shape)
        assert rank(a) == np.linalg.matrix_rank(a)
