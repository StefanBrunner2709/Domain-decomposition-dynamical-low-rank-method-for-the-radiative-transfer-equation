""" 
Grid of one 2x1d subdomain: we have points X, Y and directions PHI

    grids = subgrids(Nx=80, Ny=80, Nphi=32, nx=4)             # 4 strips in x
    grids = subgrids(80, 80, 32, ny=4)                        # 4 strips in y
    grids = subgrids(80, 80, 32, nx=4, ny=2)                  # both, even split
    grids = subgrids(80, 80, 32, nx=3, ny=2, sizes_x=[10, 50, 20])  # own sizes in x
    mine  = subgrids(80, 80, 32, 4, 2, mine=slice(2, 4))      # only one MPI rank's part



The full grid has the cell centers (k + 1/2) / Nx, k = 0...,Nx-1
"""
from dataclasses import dataclass

import numpy as np

@dataclass
class Grid:
    X: np.ndarray    # x points of the subdomain
    Y: np.ndarray    # y points of the subdomain
    Nphi: int 
    c_s: float = 1.0 # scattering constant in the subdomain
    c_t: float = 1.0 # total cross section (absorption + scattering)
    source: float = 0.0 
    min_rank: int = 5     # floor of the drop_basis

    def __post_init__(self):
        # Post init varifies the fields generated in the dataclass
        self.Nx, self.Ny = len(self.X), len(self.Y)
        assert min(self.Nx, self.Ny) >= 2, "a subdomain needs at least 2 x 2 points"
        assert self.Nphi % 4 == 0, "the four quadrants need equally many directions"
        assert 1 <= self.min_rank <= min(self.Nphi, self.Nx * self.Ny)
        self.dx = self.X[1] - self.X[0]
        self.dy = self.Y[1] - self.Y[0]
        self.dphi = 2 * np.pi / self.Nphi  # weights sum to 2 pi
        self.PHI = np.arange(self.Nphi) * self.dphi  # 2 pi is the same angle as 0

def split(N: int, n: int, sizes=None) -> list[np.ndarray]:
    """ 
    The N cell centers of [0,1] split in n parts, sizes: points per part, None = even
    
    Example:

    split (10, 3) --> split 10 points into 3 parts

    q, rem = 10 = 3 * 3 + 1 -> q = 3, rem = 1
    sizes ---> [4] * 1 + [3] * 2 --> [4, 3, 3]
    then check if the sizes sum up  and build all points of the axis
    """
    if sizes is None:
        q, rem = divmod(N, n)
        sizes = [q + 1] * rem + [q] * (n - rem) # first N % n get one more
    assert len(sizes) == n and sum(sizes) == N 
    return np.split((np.arange(N) + 0.5) / N, np.cumsum(sizes)[:-1])

def subgrids(Nx: int, Ny: int, Nphi: int, nx: int = 1, ny: int = 1, sizes_x=None,
             sizes_y=None, c_s=1.0, c_t=1.0, source=0.0, min_rank: int = 5,
             mine: slice = slice(None)) -> list[Grid]:
    """ 
    The full grid split into nx parts in x and ny parts in y, only the subgrids [mine] are build

    sizes_x, sizes_y: the points per parts (sum Nx, Ny), None = even
    c_s, c_t, source: one value for all or an array [j][i] of shape (ny, nx)
    """
    X, Y = split(Nx, nx, sizes_x), split(Ny, ny, sizes_y)
    c_s, c_t, source = (np.broadcast_to(c, (ny, nx)) for c in (c_s, c_t, source))
    return [Grid(X[i], Y[j], Nphi, float(c_s[j, i]), float(c_t[j, i]),
                 float(source[j, i]), min_rank)
            for j, i in list(np.ndindex(ny, nx))[mine]]


if __name__ == "__main__":
    # The splittings of a 20 x 20 grid: one colour and number k = j * nx + i per subgrid
    import matplotlib.pyplot as plt

    from DLR_rt.paths import plots_dir 
    own = [3, 14, 3]
    cases = {
        "nx = 4": dict(nx=4),
        "ny = 4": dict(ny=4),
        "nx = 4, ny = 2": dict(nx=4, ny=2),
        "own sizes in x and y": dict(nx=3, ny=3, sizes_x=own, sizes_y=own),
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), sharey=True)
    for ax, (title, kw) in zip(axes, cases.items()):
        for k, g in enumerate(subgrids(20, 20, 16, **kw)):
            x0, y0 = g.X[0] - g.dx / 2, g.Y[0] - g.dy / 2
            ax.add_patch(plt.Rectangle((x0, y0), g.Nx * g.dx, g.Ny * g.dy,
                                       fc=f"C{k}", ec="k", alpha=0.3))
            ax.plot(*np.meshgrid(g.X, g.Y), ".", color=f"C{k}", ms=3)
            ax.text(g.X.mean(), g.Y.mean(), k, ha="center", va="center", fontsize=14,
                    bbox=dict(fc="w", ec="none", pad=2))
        ax.set(title=title, xlabel="$x$", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    path = plots_dir() / "grid_2x1d_splitting.png"
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")



    