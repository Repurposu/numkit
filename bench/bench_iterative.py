"""Compare iterative solvers on the 1D Poisson model problem.

Run from the repository root:

    python bench/bench_iterative.py
"""

import os
import sys

# allow running as `python bench/bench_*.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bench.timing import print_table, time_fn
from numkit.solvers import conjugate_gradient, gauss_seidel, gmres, jacobi
from numkit.utils import tridiag

N = 200
TOL = 1e-8


def _poisson_system():
    a = tridiag(-1.0, np.full(N, 2.0), -1.0)
    b = np.ones(N)
    return a, b


def main():
    a, b = _poisson_system()
    solvers = {
        "jacobi": lambda: jacobi(a, b, tol=TOL, max_iter=20000),
        "gauss_seidel": lambda: gauss_seidel(a, b, tol=TOL, max_iter=20000),
        "conjugate_gradient": lambda: conjugate_gradient(a, b, tol=TOL),
        "gmres": lambda: gmres(a, b, tol=TOL, restart=30),
    }
    rows = []
    for name, fn in solvers.items():
        result = fn()
        rows.append(
            [
                name,
                result.iterations,
                result.converged,
                f"{time_fn(fn, repeat=3) * 1e3:.2f}",
            ]
        )
    print_table(
        f"Iterative solvers on the 1D Poisson problem, n = {N} "
        f"(tol = {TOL:g})",
        ["solver", "iterations", "converged", "median ms"],
        rows,
    )


if __name__ == "__main__":
    main()
