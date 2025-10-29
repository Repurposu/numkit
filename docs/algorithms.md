# Algorithm notes

Implementation notes for the algorithms in numkit, and where to read
more about each one.

## LU factorization with partial pivoting

Gaussian elimination with the largest-available pivot chosen in each
column. Returns `P, L, U` with `P @ A = L @ U`. The pivot search makes
the growth factor manageable in practice, though pathological matrices
exist. Complexity: `2 n^3 / 3` flops for the factorization, `O(n^2)`
per solve. See Golub & Van Loan, *Matrix Computations*, ch. 3.

## Cholesky factorization

For symmetric positive definite matrices the factorization `A = L L^T`
exists and needs no pivoting. About `n^3 / 3` flops, half of LU.
Positive definiteness is checked along the way: a non-positive pivot
raises `LinAlgError`. Golub & Van Loan, ch. 4.

## QR factorization

Three variants with different numerical behavior:

- **Classical Gram-Schmidt** projects each column against the original
  column. Loses orthogonality like `kappa(A)^2 * eps`.
- **Modified Gram-Schmidt** projects against the residual being built
  up. Loses orthogonality like `kappa(A) * eps` at the same flop count.
- **Householder reflections** zero whole subcolumns and are backward
  stable regardless of conditioning. This is the method of the two
  used inside the library's own least squares and eigenvalue codes.

See Trefethen & Bau, *Numerical Linear Algebra*, lectures 7-10, and
Bjorck, *Numerical Methods for Least Squares Problems*.

## Symmetric eigenvalues

The pipeline: Householder tridiagonalization (`O(2 n^3 / 3)`), then QR
iteration with the Wilkinson shift and deflation of converged
subdiagonals. Eigenvectors are recovered by inverse iteration with each
computed eigenvalue as shift. This is the classical symmetric
eigensolver; production codes use divide-and-conquer or MRRR for the
final step, which is out of scope here. See Golub & Van Loan, ch. 8.

Known limits: repeated eigenvalues are only handled heuristically, and
the full-matrix `qr_algorithm` entry point is deliberately simple
rather than fast.

## Singular value decomposition

One-sided Jacobi: rotate column pairs on the right until the columns
are pairwise orthogonal, reading singular values off the column norms.
Iterative but very accurate, and naturally handles wide matrices by
working on the transpose. The pseudoinverse drops singular values below
`max(m, n) * eps * sigma_max`. See Demmel, *Applied Numerical Linear
Algebra*, ch. 5.

## Iterative solvers

- **Jacobi / Gauss-Seidel / SOR**: stationary splittings; convergence
  guaranteed for strictly diagonally dominant or SPD systems. SOR
  needs `0 < omega < 2` and has a known optimal `omega` for the model
  Poisson problem.
- **Conjugate gradients**: for SPD systems; finite termination in `n`
  steps in exact arithmetic, convergence rate governed by
  `sqrt(kappa(A))`.
- **GMRES**: Arnoldi + least squares over the Krylov space, restarted;
  works for general nonsymmetric matrices.

All of them stop when `||b - A x|| <= tol * ||b||` and record the
residual of every iterate. See Saad, *Iterative Methods for Sparse
Linear Systems*.

## Least squares

The normal equations cost one Cholesky factorization of the `n x n`
Gram matrix but square the condition number. QR costs about twice as
much and is backward stable. SVD costs the most, is the most robust,
and is the only route that handles rank deficiency (returning the
minimum-norm solution). Rule of thumb: normal equations for
well-conditioned problems solved many times, QR by default, SVD when
rank is in question.
