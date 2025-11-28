import numpy as np
import pytest

from numkit.analysis import spectral_radius
from numkit.utils import random_spd


def test_spectral_radius_symmetric_matches_eigvalsh():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((6, 6))
    a = m + m.T
    expected = np.max(np.abs(np.linalg.eigvalsh(a)))
    assert spectral_radius(a) == pytest.approx(expected)


def test_spectral_radius_of_diagonal():
    assert spectral_radius(np.diag([1.0, -5.0, 3.0])) == pytest.approx(5.0)


def test_spectral_radius_nonsymmetric_known_value():
    # eigenvalues of [[0, 2], [1, 0]] are +- sqrt(2)
    a = np.array([[0.0, 2.0], [1.0, 0.0]])
    assert spectral_radius(a) == pytest.approx(np.sqrt(2.0))


def test_spectral_radius_of_identity():
    assert spectral_radius(np.eye(4)) == pytest.approx(1.0)


def test_spectral_radius_rejects_rectangular():
    with pytest.raises(ValueError):
        spectral_radius(np.ones((2, 3)))
