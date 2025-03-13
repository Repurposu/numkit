import numpy as np
import pytest

from numkit.analysis import cond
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
    # cond_2 of the 2x2 Hilbert matrix is exactly 19 + 4*sqrt(19)...
    # numerically it is about 19.28.
    assert cond(hilbert(2)) == pytest.approx(19.2814, rel=1e-3)


def test_cond_singular_is_inf():
    a = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert cond(a) == np.inf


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
