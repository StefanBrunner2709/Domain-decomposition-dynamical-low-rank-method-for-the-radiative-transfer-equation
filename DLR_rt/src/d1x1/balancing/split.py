"""
Strategy 2: split expensive subdomains, then reassign.

Every `every` steps, collectively on all processes:
  1) gather the measured weight, Nx and rank of every subdomain, refit the cost model
  2) plan_splits: while the best contiguous split has a block above (1 + eps) mean,
     split the heaviest subdomain of that block in the middle (decided identically
     on every process from the gathered arrays, no extra communication)
  3) the owner splits (geometry.split_sub), no data moves
  4) reassign with the estimated weights of the children, as the Balancer

The weight of a child is the parent's measured weight scaled with the cost model
(CostModel.scale); from the next rebalance on it is measured itself.
Not bit-identical to serial: a split changes the decomposition, and with drop_tol
the children are truncated.
"""
import numpy as np

from DLR_rt.src.d1x1.balancing.base import Balancer
from DLR_rt.src.d1x1.balancing.costmodel import CostModel
from DLR_rt.src.d1x1.balancing.geometry import split_sub
from DLR_rt.src.d1x1.balancing.partition import balanced_bounds, block_costs, max_block


def plan_splits(w, Nx, r, p: int, eps: float, min_size: int, max_new: int,
                cost: CostModel) -> tuple[list[int], np.ndarray]:
    """
    Global indices of the subdomains to split (in the middle) this round, sorted,
    and the weights after these splits.

    Greedy: as long as the best contiguous split (balanced_bounds) has a largest
    block above (1 + eps) mean, split the heaviest splittable subdomain of that
    block, children estimated with cost.scale (rank of the parent). Every subdomain
    at most once per round, at most max_new splits. A split that does not help
    right away is allowed (two halves of a block may be needed); at the end only
    the shortest prefix with the smallest bottleneck is kept, and only if it lowers
    the bottleneck by more than the fraction eps.
    """
    w0, Nx, r = list(map(float, w)), list(map(int, Nx)), list(map(int, r))
    w = list(w0)
    orig = list(range(len(w)))  # original index, -1 for a child of this round
    bounds = balanced_bounds(w, p)
    start = best = max_block(w, bounds)
    todo, n_keep, w_keep = [], 0, w0  # splits and weights of the best prefix
    while len(todo) < max_new and max_block(w, bounds) > (1 + eps) * sum(w) / p:
        k = int(np.argmax(block_costs(w, bounds)))
        cand = [i for i in range(bounds[k], bounds[k + 1])
                if orig[i] >= 0 and Nx[i] // 2 >= max(min_size, r[i], 2)]
        if not cand:
            break
        i = max(cand, key=lambda i: w[i])
        m = Nx[i] // 2
        todo.append(orig[i])
        w[i:i + 1] = [cost.scale(w[i], Nx[i], r[i], n, r[i]) for n in (m, Nx[i] - m)]
        Nx[i:i + 1], r[i:i + 1], orig[i:i + 1] = [m, Nx[i] - m], [r[i]] * 2, [-1, -1]
        bounds = balanced_bounds(w, p)
        if max_block(w, bounds) < best:
            best, n_keep, w_keep = max_block(w, bounds), len(todo), list(w)
    if best > (1 - eps) * start:
        return [], np.array(w0)
    return sorted(todo[:n_keep]), np.array(w_keep)


class SplitBalancer(Balancer):
    """
    eps      : tolerated imbalance: split while the best split has a block above
               (1 + eps) mean, and only if the splits lower it by more than eps
    drop_tol : truncation of the children (drop_basis), None = exact
    min_size : a subdomain is only split if both halves have >= min_size points
    max_domains : upper bound for the total number of subdomains
    """
    name = "split"

    def __init__(self, comm, bounds, eps: float = 0.1, drop_tol: float | None = 1e-6,
                 min_size: int = 16, max_domains: int = 128, **kw):
        super().__init__(comm, bounds, eps=eps, **kw)
        assert eps > 0, "eps must be positive"
        self.drop_tol, self.min_size, self.max_domains = drop_tol, min_size, max_domains
        self.cost = CostModel()
        self.splits = []  # (t, global index before the split, Nx, r)

    def rebalance(self, t, subs, w):
        self.cost.calibrate(self.comm, subs, w, self.every)
        w, Nx, r = self.gather(subs, w)
        todo, w = plan_splits(w, Nx, r, self.p, self.eps, self.min_size,
                              max_new=min(self.p, self.max_domains - len(w)),
                              cost=self.cost)
        lo, hi = self.bounds[self.rank], self.bounds[self.rank + 1]
        for g in reversed(todo):  # right to left: the local indices stay valid
            if lo <= g < hi:
                subs[g - lo:g - lo + 1] = split_sub(subs[g - lo], Nx[g] // 2,
                                                    self.drop_tol)
        self.splits += [(t, int(g), int(Nx[g]), int(r[g])) for g in todo]
        self.bounds = [b + sum(g < b for g in todo) for b in self.bounds]
        # Right after a split any gain counts (it was planned for this repartition)
        return self.reassign(subs, w, 1e-9 if todo else self.eps)

    def extra(self):
        return dict(drop_tol=self.drop_tol, min_size=self.min_size,
                    max_domains=self.max_domains, n_splits=len(self.splits),
                    splits=self.splits, cost_coef=self.cost.coef_list())
