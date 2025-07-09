"""Property-based tests for the iterative solvers.

Random strictly diagonally dominant matrices are used because they give
every stationary method a convergence guarantee, so the property under
test is the implementation, not the linear algebra.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.linalg import solve as direct_solve
from numkit.solvers import gauss_seidel, gmres, jacobi


def random_dominant(n, seed):
    """Random matrix whose diagonal dominates each row sum."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    strength = np.abs(a).sum(axis=1) + 1.0
    return a + np.diag(strength)


@settings(max_examples=20, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_jacobi_converges_on_dominant_systems(n, seed):
    a = random_dominant(n, seed)
    b = np.random.default_rng(seed + 1).standard_normal(n)
    result = jacobi(a, b, tol=1e-8, max_iter=2000)
    assert result.converged
    np.testing.assert_allclose(result.x, direct_solve(a, b), atol=1e-5)


@settings(max_examples=20, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_gauss_seidel_converges_on_dominant_systems(n, seed):
    a = random_dominant(n, seed)
    b = np.random.default_rng(seed + 1).standard_normal(n)
    result = gauss_seidel(a, b, tol=1e-8, max_iter=2000)
    assert result.converged
    np.testing.assert_allclose(result.x, direct_solve(a, b), atol=1e-5)


@settings(max_examples=20, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_gmres_converges_on_dominant_systems(n, seed):
    a = random_dominant(n, seed)
    b = np.random.default_rng(seed + 1).standard_normal(n)
    result = gmres(a, b, tol=1e-8, max_iter=500)
    assert result.converged
    np.testing.assert_allclose(result.x, direct_solve(a, b), atol=1e-5)
