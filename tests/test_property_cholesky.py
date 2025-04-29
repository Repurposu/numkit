"""Property-based tests for the Cholesky factorization."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.linalg import cholesky, cholesky_solve
from numkit.utils import random_spd


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_cholesky_reconstructs_any_spd_matrix(n, seed):
    a = random_spd(n, rng=seed)
    l = cholesky(a)
    np.testing.assert_allclose(l @ l.T, a, atol=1e-11)


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_cholesky_diagonal_is_positive(n, seed):
    a = random_spd(n, rng=seed)
    l = cholesky(a)
    assert np.all(np.diag(l) > 0)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_cholesky_solve_residual_property(n, seed):
    rng = np.random.default_rng(seed)
    a = random_spd(n, rng=seed + 1)
    b = rng.standard_normal(n)
    x = cholesky_solve(cholesky(a), b)
    residual = np.linalg.norm(a @ x - b)
    assert residual <= 1e-9 * np.linalg.norm(b) + 1e-12
