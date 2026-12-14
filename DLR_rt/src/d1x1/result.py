"""
Result of a run: the subdomains left to right, their history and what every
process did. Serial runs have one process, MPI runs are joined by mpi.gather.
"""
from dataclasses import dataclass, field

import numpy as np

from DLR_rt.src.d1x1.domains import Subdomain, Timer


@dataclass
class Proc:
    """One process: exchange / rebalance timer and, per step, what it computed."""
    timer: Timer = field(default_factory=Timer)
    busy: list[float] = field(default_factory=list)  # [step] seconds in step()
    load: list[int] = field(default_factory=list)    # [step] summed rank it held
    points: list[int] = field(default_factory=list)  # [step] grid points it held

    def record(self, subs: list[Subdomain], busy: float | None = None):
        """load and points start with the initial state, busy with the first step."""
        if busy is not None:
            self.busy.append(busy)
        self.load.append(sum(s.r for s in subs))
        self.points.append(sum(s.Nx for s in subs))


@dataclass
class RunResult:
    subs: list[Subdomain]
    time: list[float]       # [step], starts with 0
    procs: list[Proc]       # [process]
    owner: list[int]        # [subdomain] final process
    runtime: float          # wall time of the time loop (slowest process)
    snap_t: list[float]
    snap_f: list[np.ndarray]
    balance: dict           # balancer.summary(), {} without one

    @property
    def lrs(self):
        return [s.lr for s in self.subs]

    @property
    def grids(self):
        return [s.grid for s in self.subs]

    @property
    def rank_hist(self) -> list[list[int]]:
        return [s.rank_hist for s in self.subs]

    @property
    def timings(self) -> list[dict]:
        return [s.timer.times for s in self.subs]

    @property
    def n_domains(self) -> int:
        return len(self.subs)

    def f(self) -> np.ndarray:
        """Full f of all subdomains glued together in x."""
        return np.concatenate([lr.full() for lr in self.lrs])

    def timings_per_proc(self) -> list[dict]:
        """Phases summed over the subdomains of each process, plus its own timer."""
        per_proc = [dict(p.timer.times) for p in self.procs]
        for o, tim in zip(self.owner, self.timings):
            for phase, seconds in tim.items():
                per_proc[o][phase] = per_proc[o].get(phase, 0.0) + seconds
        return per_proc
