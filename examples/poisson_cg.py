import os
import sys

# allow running as `python examples/<name>.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Solve the 1D Poisson problem -u'' = f with conjugate gradients.

The second-order finite difference discretization on n interior points
gives the classic tridiagonal SPD system. The exact solution for
f(x) = sin(pi x) with zero boundary values is u(x) = sin(pi x) / pi^2,
which makes a nice accuracy check.
"""

import numpy as np

from numkit.solvers import conjugate_gradient
from numkit.utils import tridiag


def main():
    n = 100
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1.0 - h, n)

    a = tridiag(-1.0, np.full(n, 2.0), -1.0) / h**2
    b = np.sin(np.pi * x)

    result = conjugate_gradient(a, b, tol=1e-10)
    u_exact = np.sin(np.pi * x) / np.pi**2

    print(f"n          : {n}")
    print(f"converged  : {result.converged}")
    print(f"iterations : {result.iterations}")
    print(f"max error  : {np.max(np.abs(result.x - u_exact)):.3e}")


if __name__ == "__main__":
    main()
