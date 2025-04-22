import numpy as np
import pytest

from numkit.linalg import cholesky
from numkit.utils import hilbert, random_spd


def test_cholesky_reconstructs_random_spd():
    for n in range(1, 8):
        a = random_spd(n, rng=n)
        l = cholesky(a)
        np.testing.assert_allclose(l @ l.T, a, atol=1e-12)


def test_cholesky_reconstructs_hilbert():
    a = hilbert(5)
    l = cholesky(a)
    np.testing.assert_allclose(l @ l.T, a, atol=1e-12)


def test_cholesky_matches_numpy():
    a = random_spd(6, rng=4)
    np.testing.assert_allclose(
        cholesky(a), np.linalg.cholesky(a), atol=1e-12
    )


def test_cholesky_factor_is_lower_triangular():
    a = random_spd(5, rng=5)
    l = cholesky(a)
    np.testing.assert_allclose(np.triu(l, k=1), np.zeros((5, 5)))
    assert np.all(np.diag(l) > 0)


def test_cholesky_1x1():
    np.testing.assert_allclose(cholesky([[9.0]]), [[3.0]])
