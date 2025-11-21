import numpy as np
import pytest

import numkit
from numkit.utils import random_spd


def test_dispatch_solves_spd_system():
    a = random_spd(6, rng=0)
    b = np.ones(6)
    np.testing.assert_allclose(
        numkit.solve(a, b), np.linalg.solve(a, b), atol=1e-10
    )


def test_dispatch_solves_nonsymmetric_system():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 5)) + 5.0 * np.eye(5)
    b = rng.standard_normal(5)
    np.testing.assert_allclose(
        numkit.solve(a, b), np.linalg.solve(a, b), atol=1e-10
    )


def test_dispatch_symmetric_but_indefinite_falls_back_to_lu():
    # symmetric with a negative eigenvalue: Cholesky fails, LU takes over
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    b = np.array([1.0, 0.0])
    np.testing.assert_allclose(
        numkit.solve(a, b), np.linalg.solve(a, b), atol=1e-12
    )


def test_dispatch_assume_spd_raises_on_indefinite():
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        numkit.solve(a, np.ones(2), assume="spd")


def test_dispatch_assume_general_skips_cholesky():
    a = random_spd(4, rng=2)
    b = np.ones(4)
    np.testing.assert_allclose(
        numkit.solve(a, b, assume="general"),
        np.linalg.solve(a, b),
        atol=1e-10,
    )


def test_dispatch_unknown_assumption_raises():
    with pytest.raises(ValueError):
        numkit.solve(np.eye(2), np.ones(2), assume="magic")
