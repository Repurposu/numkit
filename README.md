# numkit

A numerical linear algebra toolkit built on NumPy.

numkit implements the core algorithms of numerical linear algebra in
readable, well-tested Python: matrix factorizations (LU, Cholesky, QR,
SVD), direct and iterative linear solvers, least squares fitting, and
condition-number utilities. It is meant both as a practical toolkit and
as code you can read to understand how the algorithms actually work.

The only runtime dependency is NumPy.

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
