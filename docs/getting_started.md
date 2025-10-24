# Getting started with numkit

This walkthrough covers the four everyday jobs: solving a linear system,
fitting data, solving iteratively, and checking whether a problem is
well conditioned. It assumes numkit is installed (`pip install -e .`)
and you have a Python shell open in the repository root.

## 1. Solving a linear system

`numkit.linalg.solve` does LU factorization with partial pivoting:

```python
import numpy as np
from numkit.linalg import solve, lu_decompose

a = np.array([[4.0, 3.0], [6.0, 3.0]])
b = np.array([10.0, 12.0])
x = solve(a, b)
print(a @ x)              # [10. 12.]
```

If you need the factors themselves (for determinants, repeated solves,
or just to look at them), call `lu_decompose`, which returns `P, L, U`
with `P @ A = L @ U`.

When you know the matrix is symmetric positive definite, Cholesky is
about twice as fast:

```python
from numkit.linalg import cholesky, cholesky_solve
from numkit.utils import random_spd

a = random_spd(50, rng=0)
x = cholesky_solve(cholesky(a), np.ones(50))
```

## 2. Fitting data

`polyfit` fits a polynomial in the least squares sense; coefficients
come back in ascending powers (the constant term first):

```python
from numkit.lstsq import polyfit

xs = np.linspace(0.0, 1.0, 30)
ys = 2.0 - xs + 4.0 * xs**2 + 0.02 * np.random.randn(30)
fit = polyfit(xs, ys, 2)
print(fit.x)               # about [2, -1, 4]
print(fit.residual_norm)
```

For a general design matrix `A` there are three solvers:
`lstsq_normal` (fastest, squares the condition number), `lstsq_qr`
(stable), and `lstsq_svd` (also handles rank deficiency). See
`docs/algorithms.md` for when each one is appropriate.

## 3. Iterative solves

For large sparse-flavored systems the iterative methods in
`numkit.solvers` avoid the `O(n^3)` factorization. Every solver returns
an `IterativeResult` with the solution, a convergence flag, the
iteration count, and the full residual history:

```python
from numkit.solvers import conjugate_gradient
from numkit.utils import tridiag

n = 300
a = tridiag(-1.0, np.full(n, 2.0), -1.0)   # 1D Poisson operator
result = conjugate_gradient(a, np.ones(n), tol=1e-8)
print(result.converged, result.iterations)
```

`jacobi`, `gauss_seidel` and `sor` are the classic stationary methods;
`gmres` handles nonsymmetric systems.

## 4. Is my problem well conditioned?

Check before you solve:

```python
from numkit.analysis import cond, rank
from numkit.utils import hilbert

print(cond(hilbert(8)))     # about 1.5e10: expect to lose ~10 digits
print(rank(hilbert(8)))     # still 8, but just barely
```

A large condition number does not mean the answer is wrong; it means
small errors in the data can become large errors in the answer. The
`examples/hilbert_condition.py` script demonstrates the effect.
