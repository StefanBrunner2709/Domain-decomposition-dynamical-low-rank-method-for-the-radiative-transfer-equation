"""
Contiguous splits of n subdomains onto p processes, no MPI in here.

A split is given by its bounds of length p + 1: process k owns the subdomains
bounds[k]:bounds[k+1], bounds[0] = 0, bounds[-1] = n, every process at least one.
The weights are the measured cost of every subdomain (busy seconds).
"""
import numpy as np


def even_bounds(n: int, p: int) -> list[int]:
    """Same number of subdomains per process, the first n % p get one more."""
    assert n >= p, "Need at least one subdomain per process"
    base, extra = divmod(n, p)
    return [k * base + min(k, extra) for k in range(p + 1)]


def slice_of(bounds: list[int], rank: int) -> slice:
    """The subdomains of process rank."""
    return slice(bounds[rank], bounds[rank + 1])


def owners(bounds: list[int]) -> np.ndarray:
    """Owner process of every subdomain 0..n-1."""
    return np.searchsorted(bounds, np.arange(bounds[-1]), side="right") - 1


def block_costs(weights, bounds: list[int]) -> np.ndarray:
    """Summed weight of every block, i.e. the cost of every process."""
    w = np.asarray(weights, dtype=float)
    return np.array([w[a:b].sum() for a, b in zip(bounds, bounds[1:])])


def max_block(weights, bounds: list[int]) -> float:
    """Largest block, the cost of the slowest process."""
    return float(block_costs(weights, bounds).max())


def imbalance(weights, bounds: list[int]) -> float:
    """Max / mean of the blocks, 1 = perfectly balanced."""
    c = block_costs(weights, bounds)
    return float(c.max() / c.mean())


def _probe(prefix: np.ndarray, p: int, bottleneck: float) -> list[int] | None:
    """
    Greedy split where no block is larger than bottleneck, None if there is none.

    Every process takes as many subdomains as fit, but leaves at least one for each
    of the remaining ones. Example w = [1, 1, 1, 1, 50, 60, 1, 1, 1, 1], p = 4:
    bottleneck 60 gives [0, 5, 6, 9, 10] (blocks 54, 60, 3, 1), 59 gives None.
    """
    n = len(prefix) - 1
    bounds = [0]
    for k in range(p):
        start = bounds[-1]
        if k == p - 1:
            stop = n
        else:
            # furthest stop with prefix[stop] - prefix[start] <= bottleneck
            stop = int(np.searchsorted(prefix, prefix[start] + bottleneck,
                                       side="right")) - 1
            stop = min(stop, n - (p - k - 1))
        if stop <= start or prefix[stop] > prefix[start] + bottleneck:
            return None
        bounds.append(stop)
    return bounds


def balanced_bounds(weights, p: int, rtol: float = 1e-10) -> list[int]:
    """
    Split with the smallest maximum block, by bisection over the bottleneck.

    The optimal bottleneck lies between max(sum / p, max w) and sum, _probe says
    if a bottleneck is feasible. O(p log(n) log(1/rtol)), also for large n and p.
    """
    w = np.asarray(weights, dtype=float)
    assert len(w) >= p, "Need at least one subdomain per process"
    prefix = np.concatenate(([0.0], np.cumsum(w)))  # block a:b = prefix[b] - prefix[a]
    lo = max(prefix[-1] / p, w.max())  # no split can be better than this
    hi = prefix[-1]                    # all work on one process, always feasible
    best = _probe(prefix, p, lo)
    if best is not None:               # the lower bound is reached already
        return best
    best = _probe(prefix, p, hi)
    while hi - lo > rtol * hi:
        mid = 0.5 * (lo + hi)
        cand = _probe(prefix, p, mid)
        if cand is None:
            lo = mid
        else:
            hi, best = mid, cand
    return best
