# numkit

A numerical linear algebra toolkit built on NumPy.

numkit implements the core algorithms of numerical linear algebra in
readable, well-tested Python: matrix factorizations (LU, Cholesky, QR,
eigendecomposition, SVD), direct and iterative linear solvers, least
squares fitting, and condition-number utilities. It is meant both as a
practical toolkit and as code you can read to understand how the
algorithms actually work.

The only runtime dependency is NumPy.

## Installation

numkit is still in development; for now, clone it and install in
editable mode:

```bash
git clone https://github.com/Repurposu/numkit.git
cd numkit
pip install -e .
```

To run the test suite you also need `pytest` and `hypothesis`:

```bash
pip install -e ".[test]"
python -m pytest
```

## Quickstart

```python
import numpy as np
from numkit.linalg import lu_decompose, solve, eigh, svd
from numkit.solvers import conjugate_gradient
from numkit.lstsq import polyfit
from numkit.utils import hilbert
from numkit.analysis import cond

# solve a linear system
a = np.array([[2.0, 1.0], [1.0, 3.0]])
x = solve(a, [3.0, 4.0])

# inspect a factorization
p, l, u = lu_decompose(a)      # p @ a == l @ u

# least squares: fit a quadratic through noisy points
xs = np.linspace(-1.0, 1.0, 20)
ys = 1.0 + 2.0 * xs - 3.0 * xs**2 + 0.05 * np.random.randn(20)
fit = polyfit(xs, ys, 2)
print(fit.x)                    # coefficients, ascending powers

# iterative solve for a big SPD system
n = 200
big = np.diag(np.full(n, 2.0)) - np.eye(n, k=1) - np.eye(n, k=-1)
result = conjugate_gradient(big, np.ones(n), tol=1e-10)
print(result.iterations)

# symmetric eigenvalues and the SVD
eigvals, eigvecs = eigh(a)
u_, s_, vt_ = svd(hilbert(4))

# how close to singular is this matrix?
print(cond(hilbert(6)))
```

## Roadmap

This project is being built up module by module. The rough plan:

- [x] Project scaffolding (packaging, tests, docs)
- [x] Matrix norms and conditioning utilities
- [x] LU factorization and direct solvers
- [x] Cholesky factorization for SPD systems
- [x] QR factorization (Gram-Schmidt and Householder)
- [x] Iterative solvers (Jacobi, Gauss-Seidel, SOR, CG, GMRES)
- [x] Least squares and polynomial fitting
- [x] Eigenvalue solvers for symmetric matrices
- [x] Singular value decomposition and pseudoinverse
- [x] Benchmarks and runnable examples

Each item gets its own tests as it lands.
