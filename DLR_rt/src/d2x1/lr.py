"""
Low-rank state f = U S V^T of one 2x1d subdomain and its rank adaptivity.

U: (Nx * Ny, r), x runs fastest, U^T U dx dy = I. V: (Nphi, r), V^T V dphi = I.
One sweep, here in x (in y the same with "bottom" and "top"):

    left, right = edge(lr_left, grid_left, "right"), edge(lr_right, grid_right, "left")
    lr = add_basis(lr, grid, left, right, tol, rng)
    lr = ...                                        # K, S and L step, see sweeps.py
    lr = drop_basis(lr, grid, tol)


On the whole block f = U S V^T i only want the edge points, means extracting the rows

f_edge = {U[rows]S} = K V^T

    
"""
from dataclasses import dataclass

import numpy as np

@dataclass
class LR:
    """
    f = U S V^T, U: (Nx * Ny, r), S: (r,r), V: (NPhi, r)
    """
    U: np.ndarray
    S: np.ndarray
    V: np.ndarray

    @property
    def r(self) -> int:
        return self.S.shape[0]

    def full(self) -> np.ndarray:
        return self.U @ self.S @ self.V.T

### Edges, what s subdomain needs from its neighbours

@dataclass
class Edge:
    """ 
    F = K V^T of the n points of one side K: (n, r), V:(Nphi, r)
    """
    K: np.ndarray
    V: np.ndarray
    h: float  # distance of the points: dy (left, right) or dx (bottom, top)


def edge(lr: LR, grid, side: str) -> Edge:
    """The outermost points of the subdomain on one side."""
    Nx = grid.Nx
    rows = {"left": slice(0, None, Nx), "right": slice(Nx - 1, None, Nx),
            "bottom": slice(0, Nx), "top": slice(-Nx, None)}[side]
    h = grid.dy if side in ("left", "right") else grid.dx
    return Edge(lr.U[rows] @ lr.S, lr.V, h)

#### RANK ADAPTIVITY:

def _threshold(grid, tol: float) -> float:
    """tol scaled with the size of the subdomain in x, y and phi."""
    n, w = grid.Nx * grid.Ny * grid.Nphi, grid.dx * grid.dy * grid.dphi
    return tol * np.sqrt(n * w)

def _truncated_rank(sing_val, threshold: float) -> int:
    """Smallest rank whose dropped singular values have a 2-norm below threshold."""
    dropped = np.sqrt(np.cumsum(sing_val[::-1]**2))[::-1]  # [k]: norm of sing_val[k:]
    return int(np.sum(dropped >= threshold))

def _orthonormal_new_columns(B, X, w):
    """
    New columns X made orthonormal to the basis B (B^T B w = I) and among themselves:
    Gram-Schmidt twice, then a small QR. If a column is (almost) inside span(B), they
    come from a QR of the whole [B, X] instead.
    """
    norm0 = np.linalg.norm(X, axis=0)
    for _ in range(2):
        X = X - B @ (B.T @ X * w)
    if np.any(np.linalg.norm(X, axis=0) <= 1e-10 * norm0):
        Q = np.linalg.qr(np.hstack((B, X)))[0][:, B.shape[1]:]
    else:
        Q = np.linalg.qr(X)[0]
    return Q / np.sqrt(w)


def add_basis(lr: LR, grid, edge_1: Edge, edge_2: Edge, tol: float,
              rng: np.random.Generator) -> LR:
    """
    Extend the basis by the directions that come in over two opposite edges.

    The new V are the dominant directions of the subdomain and both edges together, U
    gets as many random columns as V gets new ones. The rank never shrinks here and is
    at most min(Nphi, Nx * Ny). Below that maximum f changes by less than tol (scaled).
    """
    # STEP 1: L = V S^T of the subdomain of the edges
    L = [lr.V @ lr.S.T]
    for e in (edge_1, edge_2):
        R = np.linalg.qr(e.K, mode="r") * np.sqrt(e.h)
        L.append(e.V @ R.T)

    # Step 2: SVD of all of them together
    V_tilde, sing_val, _ = np.linalg.svd(np.hstack(L), full_matrices=False)
    V_tilde /= np.sqrt(grid.dphi)
    sing_val *= np.sqrt(grid.dphi)

    # STEP 3: new rank from tol
    r_new = max(_truncated_rank(sing_val, _threshold(grid, tol)), lr.r)
    r_new = min(r_new, grid.Nphi, grid.Nx * grid.Ny)

    # STEP 4: project S onto the new V, the rows of the new U columns stay zero
    V = V_tilde[:, :r_new]
    S = np.zeros((r_new, r_new))
    S[:lr.r] = lr.S @ (lr.V.T @ V * grid.dphi)
    
    # STEP 5: random new U columns, orthonormal to the old ones
    U = lr.U
    if r_new > lr.r:
        X = rng.random((grid.Nx * grid.Ny, r_new - lr.r))
        U = np.hstack((U, _orthonormal_new_columns(U, X, grid.dx * grid.dy)))
    return LR(U, S, V)

def drop_basis(lr: LR, grid, tol: float) -> LR:
    """
    Truncate to the smallest rank whose dropped singular values of S have a 2-norm
    below tol (scaled), but keep at least grid.min_rank.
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
