"""
One time step and the time loop of the 2x1d domain decomposition, serial.

    grids = LATTICE.grids(Nx=42, Ny=42, Nphi=32)
    res = integrate(LATTICE, grids, t_f=0.3, dt=0.5 / 42, tol=1e-5)
    res.rho()                                        # density, shape (Ny, Nx)

One step (Lie splitting), each part for all subdomains before the next one starts:

    edges left, right -> x sweep -> edges below, above -> y sweep -> collision

y_edges: which values of the neighbours the y sweep sees
    "new"  after the x sweep, as written above: needs a second exchange per step
    "old"  from the start of the step, as in the original: one exchange per step
"""
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from DLR_rt.src.d2x1.lr import LR, Edge, add_basis, drop_basis, edge
from DLR_rt.src.d2x1.problems import Problem
from DLR_rt.src.d2x1.sweeps import collision, sweep


@dataclass
class Result:
    grids: list             # [subdomain], row by row from the bottom left
    lrs: list[LR]           # [subdomain]
    nx: int                 # subdomains in x
    time: list[float]       # [step], starts with 0
    ranks: list[list[int]]  # [step][subdomain], starts with the initial ranks

    def f(self) -> np.ndarray:
        """Full f of all subdomains glued together, shape (Ny, Nx, Nphi)."""
        blocks = [lr.full().reshape(g.Ny, g.Nx, g.Nphi)
                  for lr, g in zip(self.lrs, self.grids)]
        rows = [np.concatenate(blocks[k:k + self.nx], axis=1)
                for k in range(0, len(blocks), self.nx)]
        return np.concatenate(rows, axis=0)

    def rho(self) -> np.ndarray:
        """Density int f dphi, shape (Ny, Nx)."""
        return self.f().sum(axis=2) * self.grids[0].dphi


def initial_lr(grid, rho, rng: np.random.Generator) -> LR:
    """
    f = rho(x, y) / (2 pi), filled up with random directions to rank min_rank.
    """
    n, r, w = grid.Nx * grid.Ny, grid.min_rank, grid.dx * grid.dy
    U, V = rng.random((n, r)), rng.random((grid.Nphi, r))
    U[:, 0] = rho(grid.X, grid.Y[:, None]).ravel()  # x runs fastest
    V[:, 0] = 1 / (2 * np.pi)
    U, R_U = np.linalg.qr(U)
    V, R_V = np.linalg.qr(V)
    S = np.outer(R_U[:, 0], R_V[:, 0]) * np.sqrt(w * grid.dphi)  # only column 0 counts
    return LR(U / np.sqrt(w), S, V / np.sqrt(grid.dphi))


def inflow_edge(grid, inflow, side: str) -> Edge:
    """The edge outside the domain, f = K V^T with K = I and V = f^T."""
    s, h = (grid.Y, grid.dy) if side in ("left", "right") else (grid.X, grid.dx)
    return Edge(np.eye(len(s)), inflow(side, s, grid.PHI).T, h)


def edges(lrs, grids, nx: int, inflow, axis: str) -> list[tuple[Edge, Edge]]:
    """
    The two edges that touch each subdomain: left, right (x) or below, above (y).

    Subdomain (i, j) has the number k = j * nx + i: its neighbours in x are k - 1 and
    k + 1, in y k - nx and k + nx. Without a neighbour the edge is the physical inflow.
    """
    ny = len(grids) // nx
    low, high = ("left", "right") if axis == "x" else ("bottom", "top")
    pairs = []
    for k, g in enumerate(grids):
        j, i = divmod(k, nx)
        pos, n, shift = (i, nx, 1) if axis == "x" else (j, ny, nx)
        a, b = k - shift, k + shift
        # The high side of the lower neighbour touches our low side
        e1 = (edge(lrs[a], grids[a], high) if pos > 0
              else inflow_edge(g, inflow, low))
        e2 = (edge(lrs[b], grids[b], low) if pos < n - 1
              else inflow_edge(g, inflow, high))
        pairs.append((e1, e2))
    return pairs


def transport(lrs, grids, pairs, axis: str, dt: float, tol: float) -> list[LR]:
    """The sweep in x or y with rank adaptivity, for all subdomains."""
    new = []
    for lr, g, (edge_1, edge_2) in zip(lrs, grids, pairs):
        lr = add_basis(lr, g, edge_1, edge_2, tol)
        lr = sweep(lr, g, axis, edge_1, edge_2, dt)
        new.append(drop_basis(lr, g, tol))
    return new


def step(lrs, grids, nx: int, inflow, dt: float, tol: float,
         y_edges: str = "new") -> list[LR]:
    """One time step of all subdomains."""
    left_right = edges(lrs, grids, nx, inflow, "x")
    if y_edges == "old":
        below_above = edges(lrs, grids, nx, inflow, "y")

    lrs = transport(lrs, grids, left_right, "x", dt, tol)

    if y_edges == "new":
        below_above = edges(lrs, grids, nx, inflow, "y")
    lrs = transport(lrs, grids, below_above, "y", dt, tol)

    return [collision(lr, g, dt) for lr, g in zip(lrs, grids)]


def integrate(problem: Problem, grids, t_f: float, dt: float, tol: float = 1e-6,
              y_edges: str = "new", seed: int = 0, progress: bool = True) -> Result:
    """Advance all subdomains of the problem from t = 0 to t_f."""
    assert y_edges in ("new", "old")
    nx = len(problem.widths)
    lrs = [initial_lr(g, problem.initial, np.random.default_rng([seed, k]))
           for k, g in enumerate(grids)]
    t, time, ranks = 0.0, [0.0], [[lr.r for lr in lrs]]
    n_steps = int(np.ceil(t_f / dt - 1e-9))  # the last step may be shorter
    for _ in tqdm(range(n_steps), desc="Running Simulation", disable=not progress):
        h = min(dt, t_f - t)
        lrs = step(lrs, grids, nx, problem.inflow, h, tol, y_edges)
        t += h
        time.append(t)
        ranks.append([lr.r for lr in lrs])
    return Result(grids, lrs, nx, time, ranks)


if __name__ == "__main__":
    # Density of the three problems at t = 0.3
    import matplotlib.pyplot as plt

    from DLR_rt.paths import plots_dir
    from DLR_rt.src.d2x1.problems import PROBLEMS

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (name, problem), N in zip(axes, PROBLEMS.items(), (84, 80, 80)):
        res = integrate(problem, problem.grids(N, N, 32), 0.3, 0.5 / N, tol=1e-5)
        rho = res.rho()
        im = ax.imshow(np.log10(np.maximum(rho, 1e-4 * rho.max())), origin="lower",
                       extent=(0, 1, 0, 1))
        fig.colorbar(im, ax=ax, label=r"$\log_{10} \rho$")
        ax.set(title=name, xlabel="$x$")
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    path = plots_dir() / "rho_2x1d.png"
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")
