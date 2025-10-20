import numpy as np
import pytest

from numkit.linalg import (
    eigh,
    inverse_iteration,
    power_iteration,
    qr_algorithm,
    tridiagonalize,
)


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


def test_tridiagonalize_structure():
    rng = np.random.default_rng(2)
    m = rng.standard_normal((6, 6))
    a = m + m.T
    t, q = tridiagonalize(a)
    # tridiagonal: nothing outside the three central diagonals
    np.testing.assert_allclose(np.tril(t, k=-2), np.zeros((6, 6)))
    np.testing.assert_allclose(np.triu(t, k=2), np.zeros((6, 6)))


def test_tridiagonalize_similarity():
    rng = np.random.default_rng(3)
    m = rng.standard_normal((6, 6))
    a = m + m.T
    t, q = tridiagonalize(a)
    np.testing.assert_allclose(q @ t @ q.T, a, atol=1e-11)
    np.testing.assert_allclose(q.T @ q, np.eye(6), atol=1e-12)


def test_tridiagonalize_preserves_eigenvalues():
    rng = np.random.default_rng(4)
    m = rng.standard_normal((7, 7))
    a = m + m.T
    t, _ = tridiagonalize(a)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(t), np.linalg.eigvalsh(a), atol=1e-10
    )


def test_tridiagonalize_small_sizes():
    for n in (1, 2):
        a = np.ones((n, n))
        t, q = tridiagonalize(a)
        np.testing.assert_allclose(t, a)
        np.testing.assert_allclose(q, np.eye(n))


def test_tridiagonalize_rejects_nonsymmetric():
    with pytest.raises(ValueError, match="symmetric"):
        tridiagonalize(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_qr_algorithm_matches_numpy_on_diagonal():
    a = np.diag([4.0, 1.0, 8.0, 2.0])
    np.testing.assert_allclose(qr_algorithm(a), [1.0, 2.0, 4.0, 8.0],
                               atol=1e-8)


def test_qr_algorithm_matches_numpy_on_random_symmetric():
    rng = np.random.default_rng(5)
    for n in range(2, 7):
        m = rng.standard_normal((n, n))
        a = m + m.T
        np.testing.assert_allclose(
            qr_algorithm(a), np.linalg.eigvalsh(a), atol=1e-8
        )


def test_qr_algorithm_hilbert():
    from numkit.utils import hilbert

    a = hilbert(4)
    np.testing.assert_allclose(
        qr_algorithm(a), np.linalg.eigvalsh(a), atol=1e-8
    )


def test_qr_algorithm_1x1():
    np.testing.assert_allclose(qr_algorithm([[3.5]]), [3.5])


def test_shifted_qr_matches_numpy():
    rng = np.random.default_rng(6)
    for n in range(2, 7):
        m = rng.standard_normal((n, n))
        a = m + m.T
        np.testing.assert_allclose(
            qr_algorithm(a, shift=True), np.linalg.eigvalsh(a), atol=1e-8
        )


def _clustered_symmetric():
    # eigenvalues 1 and 1.001 make unshifted iteration crawl
    rng = np.random.default_rng(7)
    m = rng.standard_normal((4, 4))
    q0, _ = np.linalg.qr(m)
    d = np.diag([1.0, 1.001, 3.0, 5.0])
    return q0 @ d @ q0.T


def test_shifted_qr_converges_when_unshifted_stalls():
    a = _clustered_symmetric()
    unshifted = qr_algorithm(a, shift=False, max_iter=100)
    shifted = qr_algorithm(a, shift=True, max_iter=100)
    expected = np.linalg.eigvalsh(a)
    np.testing.assert_allclose(shifted, expected, atol=1e-8)
    assert not np.allclose(unshifted, expected, atol=1e-8)


def test_eigh_matches_numpy_on_random_symmetric():
    rng = np.random.default_rng(8)
    for n in range(1, 8):
        m = rng.standard_normal((n, n))
        a = m + m.T
        eigvals, eigvecs = eigh(a)
        np.testing.assert_allclose(eigvals, np.linalg.eigvalsh(a), atol=1e-8)
        np.testing.assert_allclose(
            eigvecs.T @ eigvecs, np.eye(n), atol=1e-6
        )
        np.testing.assert_allclose(
            a @ eigvecs, eigvecs @ np.diag(eigvals), atol=1e-6
        )


def test_eigh_diagonal_input():
    a = np.diag([5.0, -1.0, 3.0])
    eigvals, eigvecs = eigh(a)
    np.testing.assert_allclose(eigvals, [-1.0, 3.0, 5.0], atol=1e-10)
    # columns are basis vectors ordered by ascending eigenvalue:
    # -1 -> e2, 3 -> e3, 5 -> e1
    expected = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    np.testing.assert_allclose(np.abs(eigvecs), expected, atol=1e-8)


def test_eigh_hilbert():
    from numkit.utils import hilbert

    eigvals, _ = eigh(hilbert(4))
    np.testing.assert_allclose(
        eigvals, np.linalg.eigvalsh(hilbert(4)), atol=1e-9
    )


def test_eigh_rejects_nonsymmetric():
    with pytest.raises(ValueError):
        eigh(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_shifted_qr_does_not_stall_on_regression_case():
    # seed found by the property tests: pure Rayleigh quotient shifts
    # stall on this matrix, the Wilkinson shift converges
    rng = np.random.default_rng(28592968)
    m = rng.standard_normal((5, 5))
    a = m + m.T
    np.testing.assert_allclose(
        qr_algorithm(a, shift=True), np.linalg.eigvalsh(a), atol=1e-8
    )


def test_qr_algorithm_deflates_quickly_on_block_diagonal():
    # two well separated 2x2 blocks: deflation should split them
    b1 = np.array([[2.0, 0.5], [0.5, 1.0]])
    b2 = np.array([[7.0, 0.3], [0.3, 5.0]])
    a = np.zeros((4, 4))
    a[:2, :2] = b1
    a[2:, 2:] = b2
    np.testing.assert_allclose(
        qr_algorithm(a, shift=True), np.linalg.eigvalsh(a), atol=1e-9
    )
