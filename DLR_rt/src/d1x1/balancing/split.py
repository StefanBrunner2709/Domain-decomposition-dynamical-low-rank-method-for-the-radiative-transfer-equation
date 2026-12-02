"""
Strategy 2: split expensive subdomains, then reassign.

Every `every` steps, collectively on all ranks:
  1) gather the measured weight, Nx and rank of every subdomain, refit the cost model
  2) plan_splits: while the best contiguous split has a block above (1 + eps) mean,
     split the heaviest subdomain of that block in the middle (decided identically
     on every rank from the gathered arrays, no extra communication)
  3) the owner splits (geometry.split_sub), no data moves
  4) reassign with the estimated weights of the children, as ReassignBalancer

The weight of a child is the parent's measured weight scaled with the cost model
(CostModel.scale); from the next rebalance on it is measured itself.
Not bit-identical to serial: a split changes the decomposition, and with drop_tol
the children are truncated.

    bal = SplitBalancer(comm, bounds, every=50, eps=0.1, drop_tol=1e-7)
"""
import numpy as np

from DLR_rt.src.d1x1.balancing.base import BaseBalancer
from DLR_rt.src.d1x1.balancing.costmodel import CostModel, calibrate
from DLR_rt.src.d1x1.balancing.geometry import split_sub
from DLR_rt.src.d1x1.balancing.partition import (
    balanced_bounds,
    block_costs,
    bounds_after_splits,
    max_block,
)
from DLR_rt.src.d1x1.balancing.reassign import reassign


def can_split(Nx: int, r: int, min_size: int) -> bool:
    """Both halves of a split at Nx // 2 have >= min_size, >= 2 and >= r points."""
    return Nx // 2 >= max(min_size, r, 2)


def split_weights(w, Nx, r, todo, cost: CostModel) -> np.ndarray:
    """Global weights after splitting the subdomains todo in the middle."""
    todo, out = set(todo), []
    for g, (wi, n, ri) in enumerate(zip(w, Nx, r)):
        out += ([cost.scale(wi, n, ri, m, ri) for m in (n // 2, n - n // 2)]
                if g in todo else [float(wi)])
    return np.array(out)


def plan_splits(w, Nx, r, p: int, eps: float, min_size: int, max_new: int,
                cost: CostModel) -> list[int]:
    """
    Global indices of the subdomains to split (in the middle) this round, sorted.

    Greedy: as long as the best contiguous split (balanced_bounds) has a largest
    block above (1 + eps) mean, split the heaviest splittable subdomain of that
    block, children estimated with cost.scale (rank of the parent). Every subdomain
    at most once per round, at most max_new splits. A split that does not help
    right away is allowed (two halves of a block may be needed); at the end only
    the shortest prefix with the smallest bottleneck is kept, and only if it lowers
    the bottleneck by more than the fraction eps.
    """
    w, Nx, r = list(map(float, w)), list(map(int, Nx)), list(map(int, r))
    orig = list(range(len(w)))  # original index, -1 for a child of this round
    bounds = balanced_bounds(w, p)
    start = best = max_block(w, bounds)
    todo, n_keep = [], 0
    while len(todo) < max_new and max_block(w, bounds) > (1 + eps) * sum(w) / p:
        k = int(np.argmax(block_costs(w, bounds)))
        cand = [i for i in range(bounds[k], bounds[k + 1])
                if orig[i] >= 0 and can_split(Nx[i], r[i], min_size)]
        if not cand:
            break
        i = max(cand, key=lambda i: w[i])
        m = Nx[i] // 2
        todo.append(orig[i])
        w[i:i + 1] = [cost.scale(w[i], Nx[i], r[i], n, r[i]) for n in (m, Nx[i] - m)]
        Nx[i:i + 1], r[i:i + 1], orig[i:i + 1] = [m, Nx[i] - m], [r[i]] * 2, [-1, -1]
        bounds = balanced_bounds(w, p)
        if max_block(w, bounds) < best:
            best, n_keep = max_block(w, bounds), len(todo)
    if best > (1 - eps) * start:
        return []
    return sorted(todo[:n_keep])


class SplitBalancer(BaseBalancer):
    """
    Parameters (plus every of BaseBalancer)
    ----------
    eps : float
        Tolerated imbalance: split while the best split has a block above
        (1 + eps) mean, and only if the splits lower it by more than eps.
    drop_tol : float or None
        Truncation of the children (drop_basis), None = exact.
    min_size : int
        A subdomain is only split if both halves have >= min_size grid points.
    max_domains : int
        Upper bound for the total number of subdomains.
    """
    name = "split"

    def __init__(self, comm, bounds, eps: float = 0.1, drop_tol: float | None = 1e-6,
                 min_size: int = 16, max_domains: int = 128, **kw):
        super().__init__(comm, bounds, eps=eps, **kw)
        assert eps > 0, "eps must be positive"
        self.drop_tol, self.min_size, self.max_domains = drop_tol, min_size, max_domains
        self.cost: CostModel | None = None
        self.splits = []  # (t, global index before the split, Nx, r)

    def rebalance(self, t, subs, w):
        self.cost = self.cost or CostModel(subs[0].grid.Nmu)
        calibrate(self.comm, self.cost, subs, w, self.n_steps)
        w_all, Nx, r = self.gather(subs, w)

        todo = plan_splits(w_all, Nx, r, self.p, self.eps, self.min_size,
                           max_new=min(self.p, self.max_domains - len(w_all)),
                           cost=self.cost)
        lo, hi = self.bounds[self.rank], self.bounds[self.rank + 1]
        for g in reversed(todo):  # right to left: the local indices stay valid
            if lo <= g < hi:
                subs[g - lo:g - lo + 1] = split_sub(subs[g - lo], Nx[g] // 2,
                                                    self.drop_tol)
        self.splits += [(t, int(g), int(Nx[g]), int(r[g])) for g in todo]

        # same on every rank, no second allgather. Right after a split any gain
        # counts (the split was planned for exactly this repartition)
        w_all = split_weights(w_all, Nx, r, todo, self.cost)
        self.bounds = bounds_after_splits(self.bounds, todo)
        subs, self.bounds, moved = reassign(self.comm, self.bounds, w_all, subs,
                                            1e-9 if todo else self.eps)
        return subs, moved

    def extra(self):
        coef = None if self.cost is None or self.cost.coef is None \
            else [float(c) for c in self.cost.coef]
        return dict(drop_tol=self.drop_tol, min_size=self.min_size,
                    max_domains=self.max_domains, n_splits=len(self.splits),
                    splits=self.splits, cost_coef=coef)
