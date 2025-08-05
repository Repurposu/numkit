import numpy as np
import pytest

from numkit.linalg import inverse_iteration, power_iteration


def test_power_iteration_on_diagonal():
    a = np.diag([1.0, 5.0, 2.0])
    result = power_iteration(a)
    assert result.converged
    assert result.eigval == pytest.approx(5.0)
    assert abs(abs(result.eigvec[1]) - 1.0) < 1e-6


def test_power_iteration_negative_dominant():
    a = np.diag([-7.0, 2.0, 1.0])
    result = power_iteration(a)
    assert result.converged
    assert result.eigval == pytest.approx(-7.0)


def test_power_iteration_on_random_symmetric():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((6, 6))
    a = m + m.T
    result = power_iteration(a)
    assert result.converged
    expected = max(np.linalg.eigvalsh(a), key=abs)
    assert result.eigval == pytest.approx(expected, rel=1e-6)
    # eigenvector equation
    np.testing.assert_allclose(
        a @ result.eigvec, result.eigval * result.eigvec, atol=1e-5
    )


def test_power_iteration_eigenvector_is_normalized():
    a = np.diag([3.0, 1.0])
    result = power_iteration(a)
    assert np.linalg.norm(result.eigvec) == pytest.approx(1.0)


def test_power_iteration_zero_action_returns_zero_eigenvalue():
    # starting vector lies in the null space of this rank-one-like setup
    a = np.zeros((3, 3))
    result = power_iteration(a)
    assert result.converged
    assert result.eigval == 0.0


def test_inverse_iteration_targets_nearest_eigenvalue():
    a = np.diag([1.0, 3.0, 7.0, 10.0])
    result = inverse_iteration(a, shift=2.9)
    assert result.converged
    assert result.eigval == pytest.approx(3.0)
    assert abs(abs(result.eigvec[1]) - 1.0) < 1e-6


def test_inverse_iteration_on_random_symmetric():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((5, 5))
    a = m + m.T
    np_eigs = np.linalg.eigvalsh(a)
    shift = float(np.median(np_eigs)) + 0.05
    result = inverse_iteration(a, shift=shift)
    assert result.converged
    nearest = min(np_eigs, key=lambda e: abs(e - shift))
    assert result.eigval == pytest.approx(nearest, abs=1e-6)
    np.testing.assert_allclose(
        a @ result.eigvec, result.eigval * result.eigvec, atol=1e-5
    )


def test_inverse_iteration_exact_shift_raises():
    a = np.diag([1.0, 2.0])
    with pytest.raises(np.linalg.LinAlgError):
        inverse_iteration(a, shift=1.0)
