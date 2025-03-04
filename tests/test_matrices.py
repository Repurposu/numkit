import numpy as np
import pytest

from numkit.utils import hilbert, tridiag, vandermonde


def test_hilbert_shape():
    assert hilbert(1).shape == (1, 1)
    assert hilbert(5).shape == (5, 5)


def test_hilbert_entries():
    h = hilbert(4)
    assert h[0, 0] == pytest.approx(1.0)
    assert h[0, 1] == pytest.approx(0.5)
    assert h[2, 3] == pytest.approx(1.0 / 6.0)


def test_hilbert_is_symmetric():
    h = hilbert(6)
    np.testing.assert_allclose(h, h.T)


def test_hilbert_rejects_bad_size():
    with pytest.raises(ValueError):
        hilbert(0)
    with pytest.raises(ValueError):
        hilbert(-2)


def test_vandermonde_columns_are_powers():
    x = np.array([1.0, 2.0, 3.0])
    v = vandermonde(x, 2)
    assert v.shape == (3, 3)
    np.testing.assert_allclose(v[:, 0], 1.0)
    np.testing.assert_allclose(v[:, 1], x)
    np.testing.assert_allclose(v[:, 2], x**2)


def test_vandermonde_degree_zero():
    v = vandermonde([5.0, 7.0], 0)
    assert v.shape == (2, 1)
    np.testing.assert_allclose(v, np.ones((2, 1)))


def test_vandermonde_rejects_bad_input():
    with pytest.raises(ValueError):
        vandermonde([[1.0, 2.0]], 1)
    with pytest.raises(ValueError):
        vandermonde([1.0], -1)


def test_tridiag_from_scalars():
    t = tridiag(-1.0, np.full(4, 2.0), -1.0)
    assert t.shape == (4, 4)
    np.testing.assert_allclose(np.diag(t), 2.0)
    np.testing.assert_allclose(np.diag(t, k=-1), -1.0)
    np.testing.assert_allclose(np.diag(t, k=1), -1.0)
    # everything off the three diagonals is zero
    assert np.count_nonzero(t) == 3 * 4 - 2


def test_tridiag_from_arrays():
    t = tridiag([1.0, 2.0], [4.0, 5.0, 6.0], [7.0, 8.0])
    expected = np.array(
        [[4.0, 7.0, 0.0], [1.0, 5.0, 8.0], [0.0, 2.0, 6.0]]
    )
    np.testing.assert_allclose(t, expected)


def test_tridiag_size_one():
    t = tridiag([], [3.0], [])
    np.testing.assert_allclose(t, np.array([[3.0]]))


def test_tridiag_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        tridiag([1.0], [2.0, 3.0, 4.0], 1.0)
    with pytest.raises(ValueError):
        tridiag(1.0, [], 1.0)
