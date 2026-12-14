""" 
Grid of one 1x1d subdomain: the x points X and the directions MU.

    grids = subgrids(Nx=256, Nmu=64, n=4)                     # even split, left to right
    grids = subgrids(256, 64, 4, sizes=[32, 96, 64, 64], coeffs=[1, 2, 0.5, 1])
    mine  = subgrids(256, 64, 8, mine=slice(2, 4))            # only one MPI rank's part

The full grid has the points k / (Nx + 1), k = 1..Nx; x = 0 and x = 1 are not on it
(their values are the inflow in F_b). 

The rank is not part of the grid: it is lr.r --> evolves over time
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Grid:
    X: np.ndarray   # x points of the subdomain
    Nmu: int        # mu < 0 is first half, mu > 0 is second half
    coeff: float = 1.0 # is the 1 / epsilon coefficient
    min_rank: int = 5 # floor of drop basis


    def __post_init__(self):
        assert len(self.X) >= 2, "a subdomain needs at least 2 points"
        assert self.Nmu % 2 == 0 and 1 <= self.min_rank <= self.Nmu
        self.Nx = len(self.X)
        self.dx = self.X[1] - self.X[0]
        self.MU = np.linspace(-1.0, 1.0, self.Nmu)
        self.dmu = 2.0 / self.Nmu  # weights sum to 2  

def subgrids(Nx: int, Nmu: int, n: int, sizes=None, coeffs=None, min_rank: int = 5,
             mine: slice = slice(None)) -> list[Grid]:
    """
    The full grid split into n subgrids, only the subgrids [mine] are built.

    sizes: points per subgrid (sum Nx), None = even, the first Nx % n get one more.
    coeffs: 1 / epsilon per subgrid, None = 1.
    """
    if sizes is None:
        q, rem = divmod(Nx, n)
        sizes = [q + 1] * rem + [q] * (n - rem)
    coeffs = [1.0] * n if coeffs is None else coeffs
    assert len(sizes) == len(coeffs) == n and sum(sizes) == Nx
    lo = np.cumsum([0, *sizes])
    step = 1.0 / (Nx + 1)
    return [Grid(np.arange(lo[i] + 1, lo[i + 1] + 1) * step, Nmu, coeffs[i], min_rank)
            for i in range(n)[mine]]