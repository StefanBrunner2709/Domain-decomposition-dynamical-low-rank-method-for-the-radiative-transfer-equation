"""
Strategy 1: reassign whole subdomains to the ranks from their measured load.

Every `every` steps the busy seconds per step of all subdomains are gathered, the
contiguous split with the smallest slowest rank is computed (balanced_bounds) and
the subdomains migrate to their new owners. Only the owner changes, never the
geometry; the rng moves with its subdomain, so the result stays bit-identical to
serial.

    bal = ReassignBalancer(comm, bounds, every=50, eps=0.05)
    local = integrate(subs, t_f, dt, comm=comm, balancer=bal)
"""
import numpy as np

from DLR_rt.src.d1x1.balancing.base import BaseBalancer, migrate
from DLR_rt.src.d1x1.balancing.partition import balanced_bounds, max_block, owners


def reassign(comm, bounds: list[int], w, subs, eps: float):
    """
    Best contiguous split of the global weights w, migrate if it pays.

    Hysteresis: only migrate if the slowest rank gets at least the fraction eps
    faster, else the timing noise makes the split flip between nearly equal ones.
    Returns (subs, bounds, number of subdomains that changed owner).
    """
    new = balanced_bounds(w, comm.Get_size())
    if new == bounds or max_block(w, new) > (1 - eps) * max_block(w, bounds):
        return subs, bounds, 0
    moved = int(np.sum(owners(bounds) != owners(new)))
    return migrate(comm, bounds, new, subs), new, moved


class ReassignBalancer(BaseBalancer):
    """eps: minimum relative gain of the slowest rank for a migration."""
    name = "reassign"

    def rebalance(self, t, subs, w):
        w_all, _, _ = self.gather(subs, w)
        subs, self.bounds, moved = reassign(self.comm, self.bounds, w_all, subs,
                                            self.eps)
        return subs, moved
