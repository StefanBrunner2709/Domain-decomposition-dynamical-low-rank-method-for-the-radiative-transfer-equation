"""
State of one subdomain, everything that moves with it between the MPI ranks.

Replaces the dict of parallel lists (lrs, grids, rngs, timers, rank_hist): a
split, a migration or a shift handles one object instead of five lists.
"""
from dataclasses import dataclass, field

import numpy as np

from DLR_rt.src.d1x1.domains import PhaseTimer
from DLR_rt.src.d1x1.lowrank import LR
from DLR_rt.src.grid import Grid_1x1d


@dataclass
class Subdomain:
    lr: LR
    grid: Grid_1x1d
    rng: np.random.Generator   # moves with the subdomain: results stay bit-identical
    timer: PhaseTimer = field(default_factory=PhaseTimer)
    rank_hist: list[int] = field(default_factory=list)  # [step] low rank r
    busy0: float = 0.0         # busy time at the last rebalance

    @property
    def busy(self) -> float:
        """Busy seconds of this subdomain since the start of the run."""
        return sum(self.timer.times.values())

    @property
    def Nx(self) -> int:
        return self.grid.Nx

    @property
    def r(self) -> int:
        return self.lr.r


def measured_load(subs: list[Subdomain], n_steps: int) -> np.ndarray:
    """Busy seconds per step of every subdomain since the last rebalance."""
    return np.array([(s.busy - s.busy0) / max(1, n_steps) for s in subs])
