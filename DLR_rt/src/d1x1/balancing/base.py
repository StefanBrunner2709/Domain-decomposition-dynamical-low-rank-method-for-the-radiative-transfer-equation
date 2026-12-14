"""
Dynamic load balancing: what all strategies share, and strategy 1 (reassign).

Every `every` steps (top of the time loop in solver.integrate, before the edge
exchange) Balancer.step measures the busy seconds per step of every local subdomain
since the last rebalance and hands them to rebalance(t, subs, w) -> (subs, n_moved):

    Balancer        reassign: move whole subdomains between the processes
    SplitBalancer   split expensive subdomains, then reassign       (split.py)
    ShiftBalancer   move grid rows across the process interfaces    (shift.py)

Every process always keeps a non-empty contiguous block, so the neighbours of the
edge exchange stay rank - 1 and rank + 1.
"""
import numpy as np

from DLR_rt.src.d1x1.balancing.partition import balanced_bounds, max_block, owners
from DLR_rt.src.d1x1.domains import Subdomain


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


class Balancer:
    """
    Strategy 1, reassign: the contiguous split of the measured weights with the
    smallest slowest process (balanced_bounds), the subdomains migrate to their new
    owners. Only the owner changes, never the geometry; the rng moves with its
    subdomain, so the result stays bit-identical to serial.

    bounds : current split, process k owns the subdomains bounds[k]:bounds[k+1]
    every  : rebalance every `every` steps
    eps    : minimum relative gain of the slowest process for a migration, else the
             timing noise flips between nearly equal splits. Split and shift use it
             as their tolerated imbalance, see there.
    """
    name = "reassign"

    def __init__(self, comm, bounds, every: int = 50, eps: float = 0.05):
        assert len(bounds) == comm.Get_size() + 1, "bounds must be of length p + 1"
        assert every >= 1, "every must be at least 1"
        self.comm, self.p, self.rank = comm, comm.Get_size(), comm.Get_rank()
        self.bounds = [int(b) for b in bounds]  # python ints, numpy ints are not JSON
        self.every, self.eps = every, eps
        # Only for the summary (plots, JSON), not needed for the balancing itself
        self.n_rebalances = self.n_moved = 0
        self.history = [(0.0, list(self.bounds))]  # (t, bounds) after every change
        self.layout = []  # (t, Nx of every subdomain, bounds) after every change

    ### Called by the solver

    def step(self, step: int, t: float, subs: list[Subdomain]) -> list[Subdomain]:
        """Call at the top of the time loop, collectively on all processes."""
        if step == 0 or step % self.every:
            return subs
        if not self.layout:
            self._log(0.0, subs)  # layout before the first change
        # 1) Measure: busy seconds per step of every local subdomain in this window
        w = np.array([(s.timer.total - s.busy0) / self.every for s in subs])
        # 2) - 5) The strategy: new local subdomains and how many changed owner
        subs, moved = self.rebalance(t, list(subs), w)
        assert len(subs) == self.bounds[self.rank + 1] - self.bounds[self.rank] >= 1, \
            f"process {self.rank} holds {len(subs)} subdomains, bounds say otherwise"
        for s in subs:  # the next window starts now
            s.busy0 = s.timer.total
        self.n_rebalances += 1
        self.n_moved += moved
        self._log(t, subs)
        return subs

    ### Strategy (split.py and shift.py override rebalance)

    def rebalance(self, t: float, subs: list[Subdomain], w: np.ndarray):
        """New local subdomains and the number of subdomains that changed owner."""
        w_all, _, _ = self.gather(subs, w)  # 2) all weights, the same everywhere
        return self.reassign(subs, w_all, self.eps)

    def reassign(self, subs: list[Subdomain], w, eps: float):
        """Best contiguous split of the global weights w, migrate if it pays."""
        old, new = self.bounds, balanced_bounds(w, self.p)  # 3) best split
        # 4) Hysteresis: the slowest process has to get at least eps faster
        if new == old or max_block(w, new) > (1 - eps) * max_block(w, old):
            return subs, 0
        self.bounds = new
        moved = int(np.sum(owners(old) != owners(new)))
        return migrate(self.comm, old, new, subs), moved  # 5) move the subdomains

    def gather(self, subs: list[Subdomain], w):
        """Weight, Nx and rank of every subdomain, global and the same everywhere."""
        local = [(float(wi), s.Nx, s.r) for wi, s in zip(w, subs)]
        a = np.array([x for part in self.comm.allgather(local) for x in part])
        return a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int)

    ### Logging for the summary

    def _log(self, t: float, subs: list[Subdomain]):
        sizes = [n for part in self.comm.allgather([s.Nx for s in subs]) for n in part]
        if self.bounds != self.history[-1][1]:
            self.history.append((t, list(self.bounds)))
        if not self.layout or (sizes, self.bounds) != self.layout[-1][1:]:
            self.layout.append((t, sizes, list(self.bounds)))

    def summary(self) -> dict:
        """Everything for the benchmark JSON (the same on every process)."""
        return dict(name=self.name, every=self.every, eps=self.eps,
                    n_rebalances=self.n_rebalances, n_changes=len(self.history) - 1,
                    n_moved=self.n_moved, n_domains=self.bounds[-1],
                    history=self.history, layout=self.layout, **self.extra())

    def extra(self) -> dict:
        """Strategy-specific entries of the summary."""
        return {}