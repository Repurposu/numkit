import os
import sys

# allow running as `python examples/<name>.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""PageRank by power iteration on a small link graph.

Pages are nodes; a link from i to j means i endorses j. The random walk
follows links with probability `damping` and teleports uniformly
otherwise. The stationary distribution is the dominant eigenvector of
the (nonsymmetric) transition matrix, found here with a plain power
iteration.
"""

import numpy as np

EDGES = [
    (0, 1), (0, 2),
    (1, 2),
    (2, 0),
    (3, 2),
    (4, 0), (4, 3),
    (5, 0), (5, 2), (5, 4),
    (6, 0), (6, 2),
    (7, 1), (7, 6),
]
N_PAGES = 8


def transition_matrix(edges, n):
    out_degree = np.zeros(n)
    for src, _dst in edges:
        out_degree[src] += 1.0
    m = np.zeros((n, n))
    for src, dst in edges:
        m[dst, src] = 1.0 / out_degree[src]
    return m


def main():
    damping = 0.85
    m = transition_matrix(EDGES, N_PAGES)
    teleport_fix = (1.0 - damping) / N_PAGES * np.ones(N_PAGES)

    p = np.ones(N_PAGES) / N_PAGES
    for it in range(1, 201):
        p_new = damping * (m @ p) + teleport_fix
        if np.linalg.norm(p_new - p, 1) <= 1e-12:
            p = p_new
            break
        p = p_new

    print(f"converged after {it} iterations")
    for page, score in sorted(
        enumerate(p), key=lambda pair: -pair[1]
    ):
        print(f"  page {page}: {score:.4f}")


if __name__ == "__main__":
    main()
