"""Property-based tests for the LU factorization.

These use hypothesis to draw random systems instead of a fixed example
list. Matrices are shifted by ``n * I`` so they stay comfortably away
from singular; the interesting property is whether the identities hold,
not whether singular inputs are rejected (covered elsewhere).
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.linalg import lu_decompose, solve


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_lu_factorization_identity_holds(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    p, l, u = lu_decompose(a)
    np.testing.assert_allclose(p @ a, l @ u, atol=1e-10)


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_solve_residual_is_small(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    b = rng.standard_normal(n)
    x = solve(a, b)
    residual = np.linalg.norm(a @ x - b)
    assert residual <= 1e-9 * np.linalg.norm(b) + 1e-12


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_l_and_u_have_expected_structure(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    _, l, u = lu_decompose(a)
    np.testing.assert_allclose(np.triu(l, k=1), np.zeros((n, n)))
    np.testing.assert_allclose(np.tril(u, k=-1), np.zeros((n, n)))
    np.testing.assert_allclose(np.diag(l), np.ones(n))
