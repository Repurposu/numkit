import numpy as np
import pytest

from numkit.solvers import (
    conjugate_gradient,
    gauss_seidel,
    gmres,
    jacobi,
    sor,
)
from numkit.utils import random_spd, tridiag


def dominant_tridiag(n=10):
    return tridiag(-1.0, np.full(n, 4.0), -1.0)


def test_jacobi_converges_on_diagonally_dominant_system():
    a = dominant_tridiag()
    b = np.ones(10)
    result = jacobi(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-8)


def test_jacobi_max_iter_respected():
    # iteration matrix has spectral radius 2, so this diverges
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    result = jacobi(a, np.ones(2), max_iter=25)
    assert not result.converged
    assert result.iterations == 25


def test_jacobi_zero_diagonal_raises():
    with pytest.raises(ValueError, match="diagonal"):
        jacobi(np.array([[0.0, 1.0], [1.0, 0.0]]), np.ones(2))


def test_jacobi_shape_errors():
    with pytest.raises(ValueError):
        jacobi(np.eye(3), np.ones(2))
    with pytest.raises(ValueError):
        jacobi(np.ones((2, 3)), np.ones(2))


def test_gauss_seidel_converges_on_diagonally_dominant_system():
    a = dominant_tridiag()
    b = np.ones(10)
    result = gauss_seidel(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-8)


def test_gauss_seidel_faster_than_jacobi():
    # for this model problem the Gauss-Seidel iteration matrix is the
    # square of the Jacobi one, so it needs about half the sweeps
    a = dominant_tridiag(20)
    b = np.ones(20)
    rj = jacobi(a, b, tol=1e-8)
    rgs = gauss_seidel(a, b, tol=1e-8)
    assert rj.converged and rgs.converged
    assert rgs.iterations < rj.iterations


def test_gauss_seidel_diverges_when_not_dominant():
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    result = gauss_seidel(a, np.ones(2), max_iter=25)
    assert not result.converged


def test_gauss_seidel_zero_diagonal_raises():
    with pytest.raises(ValueError, match="diagonal"):
        gauss_seidel(np.array([[0.0, 1.0], [1.0, 0.0]]), np.ones(2))


def test_sor_omega_one_matches_gauss_seidel():
    a = dominant_tridiag()
    b = np.ones(10)
    r_sor = sor(a, b, omega=1.0, tol=1e-10)
    r_gs = gauss_seidel(a, b, tol=1e-10)
    assert r_sor.iterations == r_gs.iterations
    np.testing.assert_allclose(r_sor.x, r_gs.x, atol=1e-12)


def test_sor_optimal_omega_beats_gauss_seidel():
    # for the 1D Poisson model problem (-1, 2, -1) the optimal omega is
    # known: rho_J = cos(pi / (n + 1)),
    # omega_opt = 2 / (1 + sqrt(1 - rho_J^2))
    n = 20
    a = tridiag(-1.0, np.full(n, 2.0), -1.0)
    rho = np.cos(np.pi / (n + 1))
    omega_opt = 2.0 / (1.0 + np.sqrt(1.0 - rho**2))
    b = np.ones(n)
    r_opt = sor(a, b, omega=omega_opt, tol=1e-8, max_iter=5000)
    r_gs = gauss_seidel(a, b, tol=1e-8, max_iter=5000)
    assert r_opt.converged and r_gs.converged
    assert r_opt.iterations < r_gs.iterations


def test_sor_rejects_bad_omega():
    a = dominant_tridiag(4)
    for omega in (0.0, -0.5, 2.0, 3.1):
        with pytest.raises(ValueError, match="omega"):
            sor(a, np.ones(4), omega=omega)


def test_residual_history_starts_at_initial_guess():
    a = dominant_tridiag()
    b = np.ones(10)
    result = jacobi(a, b, tol=1e-8)
    assert result.residual_history[0] == pytest.approx(np.linalg.norm(b))


def test_residual_history_length_matches_iterations():
    a = dominant_tridiag()
    b = np.ones(10)
    for solver in (jacobi, gauss_seidel):
        result = solver(a, b, tol=1e-8)
        assert len(result.residual_history) == result.iterations + 1


def test_converged_result_meets_relative_tolerance():
    a = dominant_tridiag()
    b = np.ones(10)
    tol = 1e-8
    for solver in (jacobi, gauss_seidel, sor):
        result = solver(a, b, tol=tol)
        assert result.converged
        final = np.linalg.norm(b - a @ result.x)
        assert final <= tol * np.linalg.norm(b) + 1e-15


def test_zero_right_hand_side_converges_immediately():
    a = dominant_tridiag(5)
    result = jacobi(a, np.zeros(5))
    assert result.converged
    assert result.iterations == 0
    np.testing.assert_allclose(result.x, np.zeros(5))


def test_warm_start_needs_fewer_iterations():
    a = dominant_tridiag()
    b = np.ones(10)
    x_exact = np.linalg.solve(a, b)
    cold = jacobi(a, b, tol=1e-10)
    warm = jacobi(a, b, x0=x_exact + 1e-3, tol=1e-10)
    assert warm.iterations < cold.iterations


def test_cg_solves_random_spd():
    for n in range(2, 9):
        a = random_spd(n, rng=n)
        b = np.random.default_rng(100 + n).standard_normal(n)
        result = conjugate_gradient(a, b, tol=1e-10)
        assert result.converged
        np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-7)


def test_cg_finishs_within_n_iterations_in_exact_arithmetic():
    # in exact arithmetic CG terminates after at most n steps; allow a
    # little slack for rounding
    a = random_spd(6, rng=7)
    b = np.random.default_rng(13).standard_normal(6)
    result = conjugate_gradient(a, b, tol=1e-12)
    assert result.converged
    assert result.iterations <= 7


def test_cg_on_poisson_model_problem():
    n = 30
    a = tridiag(-1.0, np.full(n, 2.0), -1.0)
    b = np.ones(n)
    result = conjugate_gradient(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-6)


def test_cg_rejects_nonsymmetric():
    a = np.array([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        conjugate_gradient(a, np.ones(2))


def test_cg_shape_errors():
    with pytest.raises(ValueError):
        conjugate_gradient(np.eye(3), np.ones(2))


def test_cg_warm_start_from_exact_solution_converges_immediately():
    a = random_spd(5, rng=3)
    b = np.random.default_rng(4).standard_normal(5)
    x_exact = np.linalg.solve(a, b)
    result = conjugate_gradient(a, b, x0=x_exact)
    assert result.converged
    assert result.iterations == 0


def test_cg_warm_start_starts_from_smaller_residual():
    # an approximate solution from a nearby system gives CG a head start:
    # the initial residual reflects the quality of the guess. The exact
    # iteration count also depends on how the error aligns with the
    # eigenvectors, so we do not assert on it.
    a = random_spd(10, rng=8)
    b = np.random.default_rng(9).standard_normal(10)
    x_approx = np.linalg.solve(a + 0.5 * np.eye(10), b)
    cold = conjugate_gradient(a, b, tol=1e-10)
    warm = conjugate_gradient(a, b, x0=x_approx, tol=1e-10)
    assert cold.converged and warm.converged
    assert warm.residual_history[0] < cold.residual_history[0]
    np.testing.assert_allclose(warm.x, np.linalg.solve(a, b), atol=1e-7)


def test_cg_residual_history_reaches_tolerance():
    a = random_spd(8, rng=5)
    b = np.random.default_rng(6).standard_normal(8)
    tol = 1e-9
    result = conjugate_gradient(a, b, tol=tol)
    assert result.converged
    assert result.residual_history[-1] <= tol * np.linalg.norm(b) + 1e-15
    assert result.residual_history[-1] < result.residual_history[0]


def nonsym_tridiag(n=12):
    # nonsymmetric but strictly diagonally dominant
    return tridiag(-2.0, np.full(n, 4.0), -1.0)


def test_gmres_solves_nonsymmetric_system():
    a = nonsym_tridiag()
    b = np.ones(12)
    result = gmres(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-8)


def test_gmres_solves_random_shifted_system():
    rng = np.random.default_rng(30)
    a = rng.standard_normal((8, 8)) + 8.0 * np.eye(8)
    b = rng.standard_normal(8)
    result = gmres(a, b, tol=1e-10)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-8)


def test_gmres_with_restarts_still_converges():
    a = nonsym_tridiag(10)
    b = np.ones(10)
    result = gmres(a, b, tol=1e-10, restart=3, max_iter=2000)
    assert result.converged
    np.testing.assert_allclose(result.x, np.linalg.solve(a, b), atol=1e-7)


def test_gmres_warm_start():
    a = nonsym_tridiag(8)
    b = np.ones(8)
    x_exact = np.linalg.solve(a, b)
    result = gmres(a, b, x0=x_exact)
    assert result.converged
    assert result.iterations == 0


def test_gmres_respects_max_iter():
    rng = np.random.default_rng(31)
    # badly conditioned, essentially divergent without enough iterations
    a = rng.standard_normal((6, 6))
    result = gmres(a, np.ones(6), tol=1e-14, max_iter=3, restart=3)
    assert result.iterations <= 3


def test_gmres_rejects_bad_restart():
    with pytest.raises(ValueError):
        gmres(np.eye(2), np.ones(2), restart=0)


def test_iterative_solvers_agree_with_lu():
    from numkit.linalg import solve as lu_solve_direct

    a = dominant_tridiag(12)
    b = np.random.default_rng(40).standard_normal(12)
    reference = lu_solve_direct(a, b)
    results = {
        "jacobi": jacobi(a, b, tol=1e-10),
        "gauss_seidel": gauss_seidel(a, b, tol=1e-10),
        "sor": sor(a, b, omega=1.25, tol=1e-10),
        "cg": conjugate_gradient(a, b, tol=1e-10),
        "gmres": gmres(a, b, tol=1e-10),
    }
    for name, result in results.items():
        assert result.converged, name
        np.testing.assert_allclose(result.x, reference, atol=1e-6,
                                   err_msg=name)
