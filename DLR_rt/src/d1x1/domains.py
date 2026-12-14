"""
Records the data that belongs into one subdomain

Meaning:

    + its low-rank state
    + the grid
    + the random generator
    + timer
    + rank history
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from DLR_rt.src.d1x1.grid import Grid, subgrids
from DLR_rt.src.d1x1.lowrank import LR


class Timer:
    """Seconds per phase, summed: with timer("PSI"): ..."""

    def __init__(self):
        self.times = {}

    @contextmanager
    def __call__(self, phase: str):
        t0 = perf_counter()
        try:
            yield
        finally:
            self.times[phase] = self.times.get(phase, 0.0) + perf_counter() - t0

    @property
    def total(self) -> float:
        return sum(self.times.values())


@dataclass
class Subdomain:
    lr: LR
    grid: Grid
    rng: np.random.Generator  # moves with the subdomain
    timer: Timer = field(default_factory=Timer)
    rank_hist: list[int] = field(default_factory=list)  # [step] lr.r
    busy0: float = 0.0  # timer.total at the last rebalance

    @property
    def Nx(self) -> int:
        return self.grid.Nx

    @property
    def r(self) -> int:
        return self.lr.r


def initial_lr(grid: Grid, r: int, rng) -> LR:
    """f = 0 (S = 0) with random orthonormal bases of rank r."""
    U, _ = np.linalg.qr(rng.random((grid.Nx, r)))
    V, _ = np.linalg.qr(rng.random((grid.Nmu, r)))
    return LR(U / np.sqrt(grid.dx), np.zeros((r, r)), V / np.sqrt(grid.dmu))


def setup(Nx: int, Nmu: int, r0: int, n: int, seed: int = 0, sizes=None, coeffs=None,
          min_rank: int | None = None, mine: slice = slice(None)) -> list[Subdomain]:
    """
    n subdomains left to right, only [mine] are built. Subdomain i depends only on
    (seed, i): (seed, i, 1) for the initial condition, (seed, i) for add_basis.
    """
    min_rank = r0 if min_rank is None else min_rank
    grids = subgrids(Nx, Nmu, n, sizes, coeffs, min_rank, mine)
    return [Subdomain(initial_lr(g, r0, np.random.default_rng([seed, i, 1])), g,
                      np.random.default_rng([seed, i]), rank_hist=[r0])
            for g, i in zip(grids, range(n)[mine])]
