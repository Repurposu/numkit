# numkit

[![CI](https://github.com/Repurposu/numkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Repurposu/numkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A numerical linear algebra toolkit built on NumPy.

numkit implements the core algorithms of numerical linear algebra in
readable, well-tested Python: matrix factorizations (LU, Cholesky, QR,
SVD), direct and iterative linear solvers, least squares fitting, and
condition-number utilities. It is meant both as a practical toolkit and
as code you can read to understand how the algorithms actually work.

The only runtime dependency is NumPy.

## What's inside

| Area | Entry points | Notes |
| --- | --- | --- |
| Factorizations | `numkit.linalg.lu_decompose`, `cholesky`, `gram_schmidt`, `householder_qr`, `svd`, `eigh`, `tridiagonalize` | LU with partial pivoting, Cholesky for SPD, classical/modified Gram-Schmidt and Householder QR, one-sided Jacobi SVD, symmetric eigensolver |
| Direct solvers | `numkit.linalg.solve`, `qr_solve`, `cholesky_solve`, `numkit.linalg.inverse`, `determinant` | built on the factorizations above |
| Iterative solvers | `numkit.solvers.jacobi`, `gauss_seidel`, `sor`, `conjugate_gradient`, `gmres` | residual tracking and warm starts included |
| Least squares | `numkit.lstsq.lstsq_normal`, `lstsq_qr`, `lstsq_svd`, `polyfit` | three methods with different stability/cost tradeoffs |
| Analysis | `numkit.analysis.cond`, `rank`, `norm_1`, `norm_2`, `norm_inf`, `norm_frobenius` | condition numbers, numerical rank, matrix norms |
| Test matrices | `numkit.utils.hilbert`, `vandermonde`, `tridiag`, `random_spd` | classic stress-test matrices |

Everything returns plain NumPy arrays (or small dataclasses with the
array plus diagnostics), and every function has a NumPy-style docstring.

## Roadmap

This project is being built up module by module. The rough plan:

- [x] Project scaffolding (packaging, tests, docs)
- [ ] Matrix norms and conditioning utilities
- [ ] LU factorization and direct solvers
- [ ] Cholesky factorization for SPD systems
- [ ] QR factorization (Gram-Schmidt and Householder)
- [ ] Iterative solvers (Jacobi, Gauss-Seidel, SOR, CG, GMRES)
- [ ] Least squares and polynomial fitting
- [ ] Eigenvalue solvers for symmetric matrices
- [ ] Singular value decomposition and pseudoinverse
- [ ] Benchmarks and runnable examples

Each item gets its own tests as it lands.
