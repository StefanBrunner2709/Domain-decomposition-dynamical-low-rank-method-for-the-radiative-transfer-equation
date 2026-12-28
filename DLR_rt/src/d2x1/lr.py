"""
The low-rank state of one 2x1d subdomain, its edges and its rank.

Notation as in the paper (Brunner, Einkemmer, Haut, arXiv 2602.14854, section 3.4):

    F = U S V^T      F[k, l] = f at the grid point k in the direction phi_l

    U: (Nx * Ny, r)  basis in space, one column = one function of (x, y)
    S: (r, r)        coefficients
    V: (Nphi, r)     basis in angle, one column = one function of phi

U and V are orthonormal: U^T U dx dy = I and V^T V dphi = I. The point (x_i, y_j) is
row k = j * Nx + i of U, so x runs fastest.

One sweep, here in x (Algorithm 6, lines 1 to 3):

    left, right = edge(lr_left, grid_left, "right"), edge(lr_right, grid_right, "left")
    lr = add_basis(lr, grid, left, right, tol)          # rank up: V learns the inflow
    lr = sweep(lr, grid, "x", left, right, dt)          # sweeps.py
    lr = drop_basis(lr, grid, tol)                      # rank down again
"""
from dataclasses import dataclass

import numpy as np

@dataclass
class LR:
    """The low-rank factors of F = U S V^T, shapes see above."""
    U: np.ndarray
    S: np.ndarray
    V: np.ndarray

    @property
    def r(self) -> int:
        """The rank."""
        return self.S.shape[0]

    def full(self) -> np.ndarray:
        """F itself, shape (Nx * Ny, Nphi). Only for tests and plots."""
        return self.U @ self.S @ self.V.T

### Edges, what a subdomain needs from its neighbours

@dataclass
class Edge:
    """
    f on the n points of one side of a subdomain: F_edge = K V^T.

    In the paper F_L = K_L V_L^T for the left and F_R = K_R V_R^T for the right
    neighbour. K: (n, r), V: (Nphi, r), much smaller than F_edge itself: (n, Nphi).
    """
    K: np.ndarray
    V: np.ndarray
    h: float  # distance of the points: dy (left, right) or dx (bottom, top)


def edge(lr: LR, grid, side: str) -> Edge:
    """
    The outermost points of a subdomain on one side, as a neighbour needs them.

    A grid point is a row of F, so the edge is a choice of rows. Only U has these rows:

        F[rows] = (U[rows] S) V^T = K V^T

    Example Nx = 4, Ny = 3, the numbers are the rows of U:

        top      8  9 10 11        left   = 0, 4, 8      every Nx-th row from 0
                 4  5  6  7        right  = 3, 7, 11     every Nx-th row from Nx - 1
        bottom   0  1  2  3        bottom = 0, 1, 2, 3   the first Nx rows
                                   top    = 8, 9, 10, 11 the last Nx rows
    """
    Nx = grid.Nx
    rows = {"left": slice(0, None, Nx), "right": slice(Nx - 1, None, Nx),
            "bottom": slice(0, Nx), "top": slice(-Nx, None)}[side]
    h = grid.dy if side in ("left", "right") else grid.dx
    return Edge(lr.U[rows] @ lr.S, lr.V, h)

#### RANK ADAPTIVITY:

def _threshold(grid, tol: float) -> float:
    """
    The limit for the dropped singular values, so that tol is an error per point.

    Dropping singular values with the 2-norm s changes f by s / sqrt(n w) on average
    (root mean square), with n points (x, y, phi) of the weight w = dx dy dphi. This is
    at most tol for s <= tol sqrt(n w). So tol means the same on every subdomain, small
    or large. (The paper compares s with tol directly.)
    """
    n, w = grid.Nx * grid.Ny * grid.Nphi, grid.dx * grid.dy * grid.dphi
    return tol * np.sqrt(n * w)

def _truncated_rank(sing_val, threshold: float) -> int:
    """
    How many singular values we have to keep (Algorithm 4, line 3; Algorithm 5, line 2).

    The smallest rank for which the dropped ones, sqrt(sum of squares), are below the
    threshold. Example with threshold 0.5:

        sing_val = [3, 1, 0.1, 0.01]
        dropped  = [3.16, 1.005, 0.1005, 0.01]    dropped[k]: error if we keep only k
        -> 2                                      keep 3 and 1, the error is 0.1005
    """
    dropped = np.sqrt(np.cumsum(sing_val[::-1]**2))[::-1]  # [k]: norm of sing_val[k:]
    return int(np.sum(dropped >= threshold))

def add_basis(lr: LR, grid, edge_1: Edge, edge_2: Edge, tol: float) -> LR:
    """
    Before a sweep: extend V so that it can represent the inflow (Algorithm 4).

    Why: in the K step f only has the directions in span(V). What flows in from a
    neighbour has other directions, and without them in V this part would be lost.

    How: collect the directions of the subdomain and of both edges in one matrix L, and
    keep its most important ones as the new V. What the neighbours have in common with
    us is only counted once, so the rank grows little.

    f stays the same up to tol: we only make room, the sweep fills it. The rank never
    shrinks here and is at most min(Nphi, Nx * Ny).

    The new columns of U are zero. The paper takes random orthonormal ones, but the sweep
    only uses K = U S, where they meet the zero rows of S and drop out. The QR after the
    K step makes U orthonormal again, so always do a sweep after add_basis.

    edge_1, edge_2: the touching edges of the two neighbours in the sweep direction.
    """
    # STEP 1: L = [V S^T, V_L S_L^T, V_R S_R^T], every column is a function of phi,
    # weighted with how much of it there is. S_L: K_L = Q S_L (QR), Q is not needed
    L = [lr.V @ lr.S.T]
    for e in (edge_1, edge_2):
        R = np.linalg.qr(e.K, mode="r") * np.sqrt(e.h)
        L.append(e.V @ R.T)

    # STEP 2: SVD, the columns of V_tilde are the directions, most important first.
    # sqrt(dphi): numpy gives V^T V = I, we want V^T V dphi = I
    V_tilde, sing_val, _ = np.linalg.svd(np.hstack(L), full_matrices=False)
    V_tilde /= np.sqrt(grid.dphi)
    sing_val *= np.sqrt(grid.dphi)

    # STEP 3: how many directions we keep, at least the old rank
    r_new = max(_truncated_rank(sing_val, _threshold(grid, tol)), lr.r)
    r_new = min(r_new, grid.Nphi, grid.Nx * grid.Ny)

    # STEP 4: the same f in the new V: S_new = [S (V_old^T V_new)] <- the old r rows
    #                                          [        0         ] <- new U columns
    V = V_tilde[:, :r_new]
    S = np.zeros((r_new, r_new))
    S[:lr.r] = lr.S @ (lr.V.T @ V * grid.dphi)

    # STEP 5: S is square, so U needs as many new columns, see above
    U = np.hstack((lr.U, np.zeros((len(lr.U), r_new - lr.r))))
    return LR(U, S, V)

def drop_basis(lr: LR, grid, tol: float) -> LR:
    """
    After a sweep: remove the directions that are not needed any more (Algorithm 5).

    The SVD S = W diag(sing_val) Z^T sorts the content of f by importance. We keep the
    first r and rotate the bases accordingly:

        F = U S V^T = (U W) diag(sing_val) (V Z)^T

    f changes by less than tol per point. At least grid.min_rank directions are kept.
    """
    W, sing_val, ZT = np.linalg.svd(lr.S)
    r = max(_truncated_rank(sing_val, _threshold(grid, tol)), grid.min_rank)
    return LR(lr.U @ W[:, :r], np.diag(sing_val[:r]), lr.V @ ZT[:r].T)


if __name__ == "__main__":
    # Left: the points edge() takes from one block, the numbers are their rows in U.
    # Right: the edges the middle block gets from its four neighbours.
    import matplotlib.pyplot as plt

    from DLR_rt.paths import plots_dir
    from DLR_rt.src.d2x1.grid import subgrids

    colors = {"left": "C0", "right": "C1", "bottom": "C2", "top": "C3"}

    def edge_points(g, side):
        """x, y of the points edge() takes: with U = S = I their rows are the 1s in K."""
        I = np.eye(g.Nx * g.Ny)
        rows = edge(LR(I, I, I), g, side).K.argmax(axis=1)
        return g.X[rows % g.Nx], g.Y[rows // g.Nx]  # row = j * Nx + i

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.2))

    g = subgrids(6, 5, 16)[0]
    for side, color in colors.items():  # two ring sizes: a corner is on two edges
        ax1.plot(*edge_points(g, side), "o", mfc="none", mew=2.5, color=color,
                 ms=24 if side in ("left", "right") else 31, label=side)
    for k in range(g.Nx * g.Ny):
        ax1.text(g.X[k % g.Nx], g.Y[k // g.Nx], k, ha="center", va="center")
    ax1.set_title("Edges of one block")

    grids = subgrids(18, 15, 16, nx=3, ny=3)  # block (i, j) is j * 3 + i, middle: 4
    for k, g in enumerate(grids):
        ax2.add_patch(plt.Rectangle((g.X[0] - g.dx / 2, g.Y[0] - g.dy / 2), g.Nx * g.dx,
                                    g.Ny * g.dy, fc="0.9" if k == 4 else "w", ec="k"))
        ax2.plot(*np.meshgrid(g.X, g.Y), "o", color="0.75", ms=5)
    for k, side, name in ((3, "right", "left neighbour"),
                          (5, "left", "right neighbour"),
                          (1, "top", "neighbour below"),
                          (7, "bottom", "neighbour above")):
        ax2.plot(*edge_points(grids[k], side), "o", color=colors[side], ms=9,
                 label=f'"{side}" of the {name}')
    ax2.set_title("Edges the middle block needs")

    for ax, scale in ((ax1, 0.35), (ax2, 1)):
        ax.set(xlabel="$x$", ylabel="$y$", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
                  frameon=False, markerscale=scale)
    fig.tight_layout()
    path = plots_dir() / "edges_2x1d.png"
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")
