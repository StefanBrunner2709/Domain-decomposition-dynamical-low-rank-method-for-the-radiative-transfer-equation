"""
What all load balancers share: when to act, measuring the load, logging.

Every `every` steps (top of the time loop in solver.integrate, before the edge
exchange) BaseBalancer.step measures the busy seconds per step of every local
subdomain since the last rebalance and hands them to the strategy's rebalance().
Each strategy only implements rebalance(t, subs, w) -> (subs, n_moved):

    reassign.ReassignBalancer   move whole subdomains between the ranks
    split.SplitBalancer         split expensive subdomains, then reassign
    shift.ShiftBalancer         move grid rows across the rank interfaces

Every rank always keeps a non-empty contiguous block, so the neighbour ranks of
the edge exchange stay rank - 1 and rank + 1.
"""
from time import perf_counter

import numpy as np
from mpi4py import MPI

from DLR_rt.src.d1x1.domains import Subdomain


def measured_load(subs: list[Subdomain], n_steps: int) -> np.ndarray:
    """Busy seconds per step of every subdomain since the last rebalance."""
    return np.array([(s.timer.total - s.busy0) / max(1, n_steps) for s in subs])


def migrate(comm, old: list[int], new: list[int], subs: list[Subdomain]):
    """
    Send every local subdomain to its owner in the new bounds.

    Pickled objects with alltoall, usually only rank - 1 and rank + 1 get something.
    """
    rank = comm.Get_rank()
    send = [[] for _ in range(comm.Get_size())]
    for g, s in zip(range(old[rank], old[rank + 1]), subs):
        send[int(np.searchsorted(new, g, side="right")) - 1].append((g, s))
    items = sorted((x for part in comm.alltoall(send) for x in part),
                   key=lambda x: x[0])
    assert [g for g, _ in items] == list(range(new[rank], new[rank + 1])), \
        "Migration lost or duplicated a subdomain"
    return [s for _, s in items]


class BaseBalancer:
    """
    Parameters
    ----------
    comm : MPI communicator
    bounds : list[int]
        Current split, rank k owns the subdomains bounds[k]:bounds[k+1].
    every : int
        Rebalance every `every` steps.
    eps : float
        Tolerated imbalance; differences below it are treated as noise. The exact
        meaning per strategy is in its docstring.
    """
    name = "base"

    def __init__(self, comm, bounds, every: int = 50, eps: float = 0.05):
        assert len(bounds) == comm.Get_size() + 1, "bounds must be of length p + 1"
        assert every >= 1, "every must be at least 1"
        self.comm = comm
        self.p, self.rank = comm.Get_size(), comm.Get_rank()
        self.bounds = [int(b) for b in bounds]  # python ints, numpy ints are not JSON
        self.every, self.eps = every, eps
        self.n_steps = 0   # length of the current measurement window in steps
        self._step0 = 0    # step of the last rebalance
        self.events = []   # (step, t, elapsed, moved) of every rebalance
        self.history = [(0.0, list(self.bounds))]  # (t, bounds) after every change
        self.layout = []   # (t, Nx of every subdomain, bounds) after every change
        self.loads = []    # (t, busy seconds per step of every rank) per rebalance

    @classmethod
    def from_local(cls, comm, n_local: int, **kw):
        """Bounds from the number of local subdomains on every rank."""
        counts = comm.allgather(n_local)
        return cls(comm, [0, *np.cumsum(counts)], **kw)

    def step(self, step: int, t: float, subs: list[Subdomain]) -> list[Subdomain]:
        """Call at the top of the time loop, collectively on all ranks."""
        if step == 0 or step % self.every:
            return subs
        t0 = perf_counter()
        if not self.layout:
            self.layout.append((0.0, self._sizes(subs), list(self.bounds)))
        self.n_steps = step - self._step0
        w = measured_load(subs, self.n_steps)
        subs, moved = self.rebalance(t, list(subs), w)
        assert len(subs) == self.bounds[self.rank + 1] - self.bounds[self.rank] >= 1, \
            f"rank {self.rank} holds {len(subs)} subdomains, bounds say otherwise"
        for s in subs:  # the next window starts now
            s.busy0 = s.timer.total
        self._step0 = step
        self._log(step, t, subs, moved, float(w.sum()), perf_counter() - t0)
        return subs

    def rebalance(self, t: float, subs: list[Subdomain], w: np.ndarray):
        """Strategy: new local subdomains and the number of migrated ones."""
        raise NotImplementedError

    def gather(self, subs: list[Subdomain], w):
        """Weight, Nx and rank of every subdomain, global and the same on all ranks."""
        local = [(float(wi), s.Nx, s.r) for wi, s in zip(w, subs)]
        a = np.array([x for part in self.comm.allgather(local) for x in part])
        return a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int)

    def _sizes(self, subs) -> list[int]:
        return [n for part in self.comm.allgather([s.Nx for s in subs]) for n in part]

    def _log(self, step, t, subs, moved, load, elapsed):
        parts = self.comm.allgather(([s.Nx for s in subs], load))
        sizes = [n for sz, _ in parts for n in sz]
        self.loads.append((t, [ld for _, ld in parts]))
        if self.bounds != self.history[-1][1]:
            self.history.append((t, list(self.bounds)))
        if (sizes, self.bounds) != tuple(self.layout[-1][1:]):
            self.layout.append((t, sizes, list(self.bounds)))
        elapsed = self.comm.allreduce(elapsed, op=MPI.MAX)
        self.events.append((step, t, elapsed, moved))

    @property
    def n_moved(self) -> int:
        return sum(e[3] for e in self.events)

    @property
    def n_domains(self) -> int:
        return self.bounds[-1]

    def summary(self) -> dict:
        """Everything for the benchmark JSON (the same on every rank)."""
        return dict(name=self.name, every=self.every, eps=self.eps,
                    n_rebalances=len(self.events), n_changes=len(self.history) - 1,
                    n_moved=self.n_moved, n_domains=self.n_domains,
                    cost=float(sum(e[2] for e in self.events)),
                    history=self.history, layout=self.layout, loads=self.loads,
                    **self.extra())

    def extra(self) -> dict:
        """Strategy-specific entries of the summary."""
        return {}
