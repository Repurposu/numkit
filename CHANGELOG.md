# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [1.0.0] - 2025-11-28

First stable release.

### Added
- `numkit.solve`: top-level dispatcher choosing between Cholesky and LU
  based on matrix structure.
- `numkit.analysis.spectral_radius` for convergence analysis of
  stationary iterations.
- MIT license, packaging metadata, CI and CodeQL workflows, docs,
  benchmarks and examples.

### Changed
- Version bumped to 1.0.0; the public API (function names and return
  types listed in the README table) is considered stable from here on.

### Added
- `numkit.analysis`: matrix norms (`norm_1`, `norm_2`, `norm_inf`,
  `norm_frobenius`), condition numbers (`cond`) and numerical `rank`.
- `numkit.linalg`: LU with partial pivoting (`lu_decompose`, `solve`,
  `determinant`, `inverse`), Cholesky (`cholesky`, `cholesky_solve`,
  `log_determinant_spd`), QR (classical and modified Gram-Schmidt,
  Householder, `qr_solve`), symmetric eigensolver (`tridiagonalize`,
  `qr_algorithm`, `eigh`, `power_iteration`, `inverse_iteration`) and
  one-sided Jacobi SVD (`svd`, `pinv`).
- `numkit.solvers`: Jacobi, Gauss-Seidel, SOR, conjugate gradients and
  restarted GMRES, all with residual history and warm starts.
- `numkit.lstsq`: least squares by normal equations, QR and SVD, plus
  `polyfit` for polynomial fitting.
- `numkit.utils`: Hilbert, Vandermonde and tridiagonal builders and a
  seeded SPD matrix generator.
- Property-based tests (hypothesis) for the factorizations, solvers,
  least squares and eigendecompositions.
- Benchmark scripts under `bench/` and runnable examples under
  `examples/`.
- CI (GitHub Actions) and CodeQL workflows.
