"""
The 2x1d test problems, that were also described in details in the
paper

df/dt + cos(phi) df/dx + sin(phi) df/dy = c_s rho / (2 pi) - c_t f + source / (2 pi)

with the density rho = int f dphi.

    grids = LATTICE.grids(Nx=42, Ny=42, Nphi=32)                # 7 x 7 subgrids
    mine  = HOHLRAUM.grids(80, 80, 32, mine=slice(0, 5))        # one MPI rank's part
    f_in  = HOHLRAUM.inflow("left", g.Y, g.PHI)                 # (Ny, Nphi)
    rho0  = LINESOURCE.initial(x, y)                            # f = rho0 / (2 pi)

One subgrid per material block, so c_s, c_t and source are constant in each. All
arrays [j][i] start at the bottom left: row j in y, column i in x.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from DLR_rt.src.d2x1.grid import Grid, subgrids

def no_inflow(side: str, s, PHI) -> np.ndarray:
    return np.zeros((len(s), len(PHI)))

def left_inflow(side: str, s, PHI) -> np.ndarray:
    """f = 1 enters on the whole left side, in all directions with cos(phi) > 0."""
    enters = np.cos(PHI) > 1e-12  # not > 0: cos(pi / 2) is 6e-17 in floating point
    return np.tile(1.0 * (enters & (side == "left")), (len(s), 1))

def zero(x, y):
    return 0.0 * (x + y)

def peak(x, y):
    """The sharp peak at (0.5, 0.5) of the original solver."""
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    return np.exp(-r / (2 * 0.05**2)) / (2 * np.pi * 0.001**2)

@dataclass(frozen=True)
class Problem:
    widths: tuple                   # of the blocks, the same in x and y, sum 1
    c_s: np.ndarray | float = 1.0   # scattering, one value or [j][i]
    c_t: np.ndarray | float = 1.0   # total cross section
    source: np.ndarray | float = 0.0
    inflow: Callable = no_inflow    # (side, points on the side, PHI) -> f
    initial: Callable = zero        # (x, y) -> density rho(t = 0)

    def sizes(self, N: int) -> list[int]:
        """Points per block, they have to fit: no block border inside a cell."""
        exact = np.array(self.widths) * N
        sizes = np.rint(exact).astype(int)
        assert np.allclose(sizes, exact), f"{N} points do not fit the blocks"
        return sizes.tolist()

    def grids(self, Nx: int, Ny: int, Nphi: int, min_rank: int = 5,
              mine: slice = slice(None)) -> list[Grid]:
        n = len(self.widths)
        return subgrids(Nx, Ny, Nphi, n, n, self.sizes(Nx), self.sizes(Ny), self.c_s,
                        self.c_t, self.source, min_rank, mine)

# Lattice problem: absorbers (1)  in a scattering medium, (0) source in the middle block

ABSORBER = np.array([[0, 0, 0, 0, 0, 0, 0],
                     [0, 1, 0, 1, 0, 1, 0],
                     [0, 0, 1, 0, 1, 0, 0],
                     [0, 1, 0, 0, 0, 1, 0],
                     [0, 0, 1, 0, 1, 0, 0],
                     [0, 1, 0, 0, 0, 1, 0],
                     [0, 0, 0, 0, 0, 0, 0]])
MIDDLE = np.zeros((7, 7))
MIDDLE[3, 3] = 1.0

LATTICE = Problem(widths=(1 / 7,) * 7, c_s=1.0 - ABSORBER, c_t=1.0 + 9.0 * ABSORBER,
                  source=MIDDLE)

### Hohlraum: absorbing walls (1) around vacuum (0), inflow from the left

WALL = np.array([[1, 1, 1, 1, 1],
                 [0, 0, 0, 0, 1],
                 [1, 0, 1, 0, 1],
                 [0, 0, 0, 0, 1],
                 [1, 1, 1, 1, 1]])

HOHLRAUM = Problem(widths=(0.05, 0.2, 0.5, 0.2, 0.05), c_s=0.0, c_t=100.0 * WALL,
                   inflow=left_inflow)

### Linesource: a sharp peak in the middle of a scattering medium

LINESOURCE = Problem(widths=(1 / 8,) * 8, initial=peak)

PROBLEMS = {"lattice": LATTICE, "hohlraum": HOHLRAUM, "linesource": LINESOURCE}


if __name__ == "__main__":
    # Materials: vacuum white, scattering blue, absorber grey; source / peak red
    import matplotlib.pyplot as plt

    from DLR_rt.paths import plots_dir

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (name, problem) in zip(axes, PROBLEMS.items()):
        for k, g in enumerate(problem.grids(280, 280, 16)):
            x0, y0 = g.X[0] - g.dx / 2, g.Y[0] - g.dy / 2
            color = "C3" if g.source else "C0" if g.c_s else "0.4" if g.c_t else "w"
            ax.add_patch(plt.Rectangle((x0, y0), g.Nx * g.dx, g.Ny * g.dy, fc=color,
                                       ec="k", lw=0.5, alpha=0.5))
            ax.text(g.X.mean(), g.Y.mean(), k, ha="center", va="center", fontsize=9)
            if problem.initial(g.X[:, None], g.Y).max() > 1.0:
                ax.plot(0.5, 0.5, "o", color="C3", ms=8)
            if x0 < 1e-12 and problem.inflow("left", g.Y, g.PHI).any():
                ax.annotate("", (0.0, g.Y.mean()), (-0.08, g.Y.mean()),
                            arrowprops=dict(color="C3", width=1.5, headwidth=7),
                            annotation_clip=False)
        ax.set(title=name, xlabel="$x$", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    path = plots_dir() / "problems_2x1d.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved {path}")