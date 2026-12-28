"""
One time step and the time loop of the 2x1d domain decomposition, serial and MPI.

    grids = LATTICE.grids(Nx=42, Ny=42, Nphi=32)
    res = integrate(LATTICE, grids, t_f=0.3, dt=0.5 / 42, tol=1e-5)
    res.rho()                                        # density, shape (Ny, Nx)

    res = integrate(LATTICE, grids, 0.3, 0.5 / 42, comm=MPI.COMM_WORLD)  # see mpi.py

One step (Lie splitting), each part for all subdomains before the next one starts:

    edges left, right -> x sweep -> edges below, above -> y sweep -> collision

y_edges: which values of the neighbours the y sweep sees
    "new"  after the x sweep, as written above: needs a second exchange per step
    "old"  from the start of the step, as in the original: one exchange per step

Every subdomain has a global number k = j * nx + i (column i, row j). lrs is a dict
{k: LR}: all subdomains in a serial run, only its own ones on an MPI process. The grids
are small, every process has the full list.
"""
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from DLR_rt.src.d2x1.lr import LR, Edge, add_basis, drop_basis, edge
from DLR_rt.src.d2x1.problems import Problem
from DLR_rt.src.d2x1.sweeps import collision, sweep


OPPOSITE = {"left": "right", "right": "left", "bottom": "top", "top": "bottom"}
SIDES = {"x": ("left", "right"), "y": ("bottom", "top")}


@dataclass
class Result:
    grids: list                  # [subdomain], row by row from the bottom left
    lrs: dict[int, LR]           # {subdomain: state at t_f}
    nx: int                      # subdomains in x
    time: list[float]            # [step], starts with 0
    ranks: dict[int, list[int]]  # {subdomain: rank per step}, starts at t = 0

    def f(self) -> np.ndarray:
        """Full f of all subdomains glued together, shape (Ny, Nx, Nphi)."""
        blocks = [self.lrs[k].full().reshape(g.Ny, g.Nx, g.Nphi)
                  for k, g in enumerate(self.grids)]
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


def neighbour(k: int, side: str, nx: int, ny: int) -> int | None:
    """
    Number of the subdomain next to k on one side, None at the border of the domain.

    Example nx = 3, ny = 2:      3  4  5      right of 3 -> 4,  top of 1 -> 4
                                 0  1  2      right of 2 -> None (not 3)
    """
    j, i = divmod(k, nx)  # k = j * nx + i: row j, column i
    if side == "left":
        i -= 1
    elif side == "right":
        i += 1
    elif side == "bottom":
        j -= 1
    elif side == "top":
        j += 1
    inside = 0 <= i < nx and 0 <= j < ny
    return j * nx + i if inside else None


def edges(lrs, grids, nx: int, inflow, axis: str, halo=None) -> dict:
    """{k: (edge_1, edge_2)}, what touches k: left, right (x) or below, above (y)."""
    # 1. The own edges, as the neighbours need them
    known = {(k, side): edge(lr, grids[k], side)
             for k, lr in lrs.items() for side in SIDES[axis]}

    # 2. MPI: swap edges with the other processes. The only communication of a step
    if halo is not None:
        known |= halo.exchange(known)

    # 3. What touches k on the left is the right edge of the left neighbour
    def touching(k, side):
        b = neighbour(k, side, nx, len(grids) // nx)
        if b is None:
            return inflow_edge(grids[k], inflow, side)
        return known[b, OPPOSITE[side]]

    return {k: tuple(touching(k, side) for side in SIDES[axis]) for k in lrs}


def transport(lrs, grids, touching, axis: str, dt: float, tol: float) -> dict[int, LR]:
    """The sweep in x or y with rank adaptivity, for all own subdomains."""
    new = {}
    for k, lr in lrs.items():
        lr = add_basis(lr, grids[k], *touching[k], tol)
        lr = sweep(lr, grids[k], axis, *touching[k], dt)
        new[k] = drop_basis(lr, grids[k], tol)
    return new


def step(lrs, grids, nx: int, inflow, dt: float, tol: float, y_edges: str = "new",
         halo=None) -> dict[int, LR]:
    """One time step of all own subdomains."""
    left_right = edges(lrs, grids, nx, inflow, "x", halo)
    if y_edges == "old":
        below_above = edges(lrs, grids, nx, inflow, "y", halo)

    lrs = transport(lrs, grids, left_right, "x", dt, tol)

    if y_edges == "new":
        below_above = edges(lrs, grids, nx, inflow, "y", halo)
    lrs = transport(lrs, grids, below_above, "y", dt, tol)

    return {k: collision(lr, grids[k], dt) for k, lr in lrs.items()}


def integrate(problem: Problem, grids, t_f: float, dt: float, tol: float = 1e-6,
              y_edges: str = "new", seed: int = 0, progress: bool = True,
              comm=None) -> Result:
    """
    Advance all subdomains of the problem from t = 0 to t_f.

    comm: None = serial. MPI: every process computes and returns only its own
    subdomains, mpi.gather joins them.
    """
    assert y_edges in ("new", "old")
    nx, own, halo = len(problem.widths), range(len(grids)), None
    if comm is not None:
        from DLR_rt.src.d2x1.mpi import Halo  # mpi4py only for MPI runs
        halo = Halo(comm, grids, nx)
        own, progress = halo.own, progress and comm.Get_rank() == 0

    lrs = {k: initial_lr(grids[k], problem.initial, np.random.default_rng([seed, k]))
           for k in own}
    t, time, ranks = 0.0, [0.0], {k: [lr.r] for k, lr in lrs.items()}
    n_steps = int(np.ceil(t_f / dt - 1e-9))  # the last step may be shorter
    for _ in tqdm(range(n_steps), desc="Running Simulation", disable=not progress):
        h = min(dt, t_f - t)
        lrs = step(lrs, grids, nx, problem.inflow, h, tol, y_edges, halo)
        t += h
        time.append(t)
        for k, lr in lrs.items():
            ranks[k].append(lr.r)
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
