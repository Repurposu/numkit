"""Property-based tests comparing the least squares methods.

Random Gaussian tall matrices have full column rank with probability one,
so both methods should succeed and agree; the tolerances are loose enough
to absorb the extra rounding the normal equations introduce on
ill-conditioned draws.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from numkit.lstsq import lstsq_normal, lstsq_qr


@settings(max_examples=25, deadline=None)
@given(
    m=st.integers(min_value=2, max_value=8),
    n=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_normal_and_qr_agree(m, n, seed):
    if m < n:
        return
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, n))
    b = rng.standard_normal(m)
    x_n = lstsq_normal(a, b).x
    x_q = lstsq_qr(a, b).x
    np.testing.assert_allclose(x_n, x_q, atol=1e-6, rtol=1e-6)


@settings(max_examples=25, deadline=None)
@given(
    m=st.integers(min_value=2, max_value=8),
    n=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_optimality_condition_holds(m, n, seed):
    if m < n:
        return
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, n))
    b = rng.standard_normal(m)
    x = lstsq_qr(a, b).x
    # residual must be orthogonal to the column space of A
    np.testing.assert_allclose(
        a.T @ (b - a @ x), np.zeros(n), atol=1e-9
    )


@settings(max_examples=25, deadline=None)
@given(
    m=st.integers(min_value=2, max_value=8),
    n=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_residual_never_larger_than_b(m, n, seed):
    if m < n:
        return
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, n))
    b = rng.standard_normal(m)
    result = lstsq_qr(a, b)
    # x = 0 is always a candidate, so the fit can only help
    assert result.residual_norm <= np.linalg.norm(b) + 1e-12
