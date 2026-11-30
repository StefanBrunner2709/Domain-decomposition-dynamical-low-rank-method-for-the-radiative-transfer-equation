"""
Dynamic load balancing of the MPI ranks for the 1x1d domain decomposition.

Every `every` steps (top of the time loop in mpi.integrate_mpi, before the edge
exchange) the weights of all subdomains are gathered, a new contiguous split is
computed with partition.balanced_bounds and the subdomains are migrated to their
new owners.

Only the owner of a subdomain changes, not its geometry. Every rank keeps a
contiguous, non-empty block, so the neighbours stay rank-1 and rank+1. The random
generator moves with its subdomain, so the result stays bit-identical to serial.

Usage:
    bal = Balancer.from_local(comm, n_local, every=10, weights="model")
    local = integrate_mpi(..., balancer=bal)

SplitBalancer also changes the geometry: it splits subdomains that are too expensive
and merges cheap neighbours on the same rank (rebalance_split), then migrates as
Balancer. Same interface:
    bal = SplitBalancer.from_local(comm, n_local, every=10, weights="measured",
                                   eps=0.1, drop_tol=1e-6, min_size=16)
InterfaceBalancer (shift.py) keeps the subdomains and moves the interfaces between
the ranks by whole rows.

Weights: "measured" busy times, the "model" (Nx + Nmu) r^2 + r^3, or the
"calibrated" cost model (costmodel.CostModel), fitted at every rebalance to the
measured busy times of all subdomains. The plain model misses the fixed cost per
subdomain (~0.9 ms per step, see benchmarks/d1x1/costmodel.py) and predicts the
cost of small subdomains 80-90 % too low.
"""
from time import perf_counter

import numpy as np
from mpi4py import MPI

from DLR_rt.src.d1x1.costmodel import CostModel, cost_features
from DLR_rt.src.d1x1.partition import balanced_bounds, max_block, model_weights, owners
from DLR_rt.src.d1x1.rebalance_split import (
    accept_merge,
    bounds_after_merges,
    bounds_after_splits,
    child_weight,
    children_of,
    merge_domains,
    merge_local,
    merged_weight,
    plan_merges,
    plan_splits,
    split_local,
)


def migrate(comm, old: list[int], new: list[int], domains: dict) -> dict:
    """
    Send every local subdomain to its owner in the new split.

    domains: dict of lists of the local subdomains (left to right), all of the
    same length. Returns the same keys with the local subdomains of the new split.
    Pickled objects with alltoall, usually only rank-1 and rank+1 get something.
    """
    rank, p = comm.Get_rank(), comm.Get_size()
    keys = list(domains)
    send = [[] for _ in range(p)]
    for j, g in enumerate(range(old[rank], old[rank + 1])):
        dest = int(np.searchsorted(new, g, side="right")) - 1
        send[dest].append((g, [domains[k][j] for k in keys]))

    items = sorted((x for part in comm.alltoall(send) for x in part),
                   key=lambda x: x[0])
    assert [g for g, _ in items] == list(range(new[rank], new[rank + 1])), \
        "Migration lost or duplicated a subdomain"
    return {k: [vals[i] for _, vals in items] for i, k in enumerate(keys)}


class Balancer:
    """
    Dynamic repartitioning of the contiguous blocks of subdomains every `every` steps.

    Parameters
    ----------
    comm: MPI communicator
    bounds : list[int]
        Current split, rank k owns bounds[k]:bounds[k+1]. Same on every rank.
    every : int
        Repartition every `every` steps.
    weights: "model", "measured" or "calibrated"
        "model": (Nx + Nmu) r^2 + r^3 from the current ranks of the subdomains,
        "measured": the busy time per subdomain since the last rebalance,
        "calibrated": the calibrated cost model with the current ranks (smooth, no
        timing noise). Until the first fit (a few rebalances) the measured weights.
    min_gain : float
        Hysteresis: only migrate if the new split lowers the largest block cost by
        at least this fraction (0.05 = 5 %). Without it the noise of the measured
        weights makes the split flip back and forth between nearly equal splits.
    """

    def __init__(self, comm, bounds, every: int = 10, weights: str = "measured",
                 min_gain: float = 0.05):
        assert weights in ("model", "measured", "calibrated"), \
            f"Unknown weights {weights}"
        assert len(bounds) == comm.Get_size() + 1, "bounds must be of length p+1"
        assert every >= 1, "every must be at least 1"
        self.comm = comm
        self.bounds = [int(b) for b in bounds]  # python ints, numpy ints are not JSON
        self.every = every
        self.weights = weights
        self.min_gain = min_gain
        self._busy0 = None  # busy time per local subdomain at the last rebalance
        self._step0 = 0     # step of the last rebalance
        self.history = [(0.0, list(self.bounds))]  # (t, bounds) after every change
        self.events = []  # (step, moved, cost) of every rebalance
        # Calibrated cost model, fitted at every rebalance if calibrate is set
        # (subclasses that need the cost of hypothetical subdomains set it too)
        self.calibrate = weights == "calibrated"
        self.cost: CostModel | None = None

    @classmethod
    def from_local(cls, comm, n_local: int, **kw):
        """Builds the bounds from the number of local subdomains on every rank."""
        counts = comm.allgather(n_local)
        return cls(comm, [0, *np.cumsum(counts)], **kw)

    @property
    def n_moved(self) -> int:
        return sum(moved for _, moved, _ in self.events)

    def summary(self) -> dict:
        """Everything for the benchmark JSON (the same on every rank)."""
        return dict(every=self.every, weights=self.weights, min_gain=self.min_gain,
                    n_rebalances=len(self.events),
                    n_changes=len(self.history) - 1, n_moved=self.n_moved,
                    cost=float(sum(c for _, _, c in self.events)),
                    history=self.history,
                    cost_coef=None if self.cost_fn() is None
                    else [float(c) for c in self.cost.coef])

    def _busy(self, timers) -> np.ndarray:
        """Busy time of every local subdomain since the last rebalance."""
        now = np.array([sum(tm.times.values()) for tm in timers])
        return now - self._busy0 if self._busy0 is not None else now

    def _calibrate(self, domains: dict, step: int) -> np.ndarray:
        """
        Busy seconds per step of every local subdomain since the last rebalance, and
        these samples (with their Nx and rank history) of all ranks into the cost
        model, refitted. One allgather; every rank gets the same samples and fit.
        """
        n_steps = max(1, step - self._step0)
        Nmu = domains["grids"][0].Nmu
        if self.cost is None:
            self.cost = CostModel(Nmu)
        w = self._busy(domains["timers"]) / n_steps
        feats = [cost_features(g.Nx, Nmu, h[-n_steps:])
                 for g, h in zip(domains["grids"], domains["rank_hist"])]
        for f, y in self.comm.allgather((feats, w.tolist())):
            self.cost.add(f, y)
        self.cost.fit()
        return w

    def cost_fn(self):
        """The calibrated cost(Nx, r) once it is fitted, else None (plain model)."""
        return self.cost if self.cost is not None and self.cost.coef is not None \
            else None

    def _local_weights(self, domains: dict) -> np.ndarray:
        """Weight of every local subdomain: model, calibrated or busy time."""
        if self.weights == "model":  # current rank = last entry of the history
            return model_weights(domains["grids"],
                                 [[h[-1]] for h in domains["rank_hist"]])
        if self.weights == "calibrated" and self.cost_fn() is not None:
            return np.array([float(self.cost(g.Nx, h[-1])) for g, h in
                             zip(domains["grids"], domains["rank_hist"])])
        return self._busy(domains["timers"])  # measured, calibrated before the fit

    def _finish(self, step: int, domains: dict):
        """Reset the busy counters at the end of a rebalance."""
        self._busy0 = np.array([sum(tm.times.values()) for tm in domains["timers"]])
        self._step0 = step

    def step(self, step: int, t: float, domains: dict) -> dict:
        """
        Call at the top of the time loop, collectively on all ranks.

        domains: dict "lrs", "grids", "rngs", "timers", "rank_hist".
        Returns the same dict, or a new one if subdomains were migrated.
        """
        if step == 0 or step % self.every:
            return domains

        t0 = perf_counter()
        if self.calibrate:
            self._calibrate(domains, step)
        local = self._local_weights(domains)
        w = np.concatenate(self.comm.allgather(np.asarray(local, dtype=float)))
        new = balanced_bounds(w, self.comm.Get_size())
        if max_block(w, new) > (1.0 - self.min_gain) * max_block(w, self.bounds):
            new = self.bounds  # gain too small for a migration (hysteresis)

        moved = 0
        if new != self.bounds:
            moved = int(np.sum(owners(self.bounds) != owners(new)))
            domains = migrate(self.comm, self.bounds, new, domains)
            self.bounds = new
            self.history.append((t, list(new)))

        self._finish(step, domains)
        cost = self.comm.allreduce(perf_counter() - t0, op=MPI.MAX)
        self.events.append((step, moved, cost))
        return domains


class SplitBalancer(Balancer):
    """
    Adaptive geometry: split expensive subdomains, migrate, merge cheap neighbours.

    Every `every` steps, collectively on all ranks:
      1) gather weight, Nx and rank of every subdomain (one allgather)
      2) split: while the best contiguous split has a block above (1 + eps) * mean,
         split the heaviest subdomain of that block in the middle
         (rebalance_split.plan_splits), on its owner, no data moves
      3) repartition with balanced_bounds and migrate, as Balancer
      4) merge neighbouring subdomains on the same rank whose summed weight is below
         merge_frac * mean block cost (rebalance_split.plan_merges), if the merged
         (truncated) rank keeps it cheap and its rank's block does not become the
         slowest (rebalance_split.accept_merge)
    Splits and repartition are decided from the gathered global arrays, the same on
    every rank, so the bounds are updated without further communication; only the
    accepted merges are shared (one small allgather).

    weights "measured": busy time per subdomain since the last rebalance; the
    weight of a new child is the parent's time scaled with the cost model
    (rebalance_split.child_weight) until it is measured at the next rebalance.
    weights "model": (Nx + Nmu) r^2 + r^3 with the current ranks.
    weights "calibrated": the calibrated cost model with the current ranks.
    The costs of children and merged subdomains always come from the calibrated
    cost model once it is fitted (calibrate=True), before that from the plain model.

    Unlike Balancer the result is not bit-identical to serial: a split or merge
    changes the decomposition (like running with other subdomains from then on),
    and with drop_tol the factorisation is truncated.

    Parameters (plus every, weights, min_gain of Balancer)
    ----------
    eps : float
        Tolerated imbalance of the largest block, split above (1 + eps) * mean.
    drop_tol : float or None
        Truncation of the children / merged subdomain (drop_basis), None = exact.
    min_size : int
        A subdomain is only split if both halves have >= min_size grid points.
    max_domains : int
        Upper bound for the total number of subdomains.
    max_splits : int or None
        Splits per rebalance, None = number of ranks.
    merge_frac : float
        Merge a pair on one rank if its weight is below merge_frac * mean block.
        0 switches merging off. Has to stay well below 1, else merges and splits
        undo each other.
    calibrate : bool
        Fit the calibrated cost model at every rebalance and use it for the costs of
        children and merged subdomains. False: always the plain model.
    """

    def __init__(self, comm, bounds, eps: float = 0.1, drop_tol: float | None = 1e-6,
                 min_size: int = 16, max_domains: int = 128,
                 max_splits: int | None = None, merge_frac: float = 0.25,
                 calibrate: bool = True, **kw):
        super().__init__(comm, bounds, **kw)
        self.calibrate = calibrate or self.weights == "calibrated"
        assert eps > 0, "eps must be positive"
        assert 0 <= merge_frac < 1, "merge_frac must be in [0, 1)"
        self.eps, self.drop_tol, self.min_size = eps, drop_tol, min_size
        self.max_domains, self.merge_frac = max_domains, merge_frac
        self.max_splits = comm.Get_size() if max_splits is None else max_splits
        self.splits = []   # (step, t, global index before the split, Nx, r)
        self.merges = []   # (step, t, global index of the left one, Nx left, Nx right)
        self.layout = []   # (t, Nx of every subdomain, bounds) after every change

    def _gather(self, local_w, domains):
        """Weight, Nx and rank of every subdomain, global, the same on all ranks."""
        local = np.array([[wi, g.Nx, h[-1]] for wi, g, h in
                          zip(local_w, domains["grids"], domains["rank_hist"])], float)
        allv = np.concatenate(self.comm.allgather(local.reshape(-1, 3)))
        return allv[:, 0], allv[:, 1].astype(int), allv[:, 2].astype(int)

    def _check_local(self, domains):
        rank = self.comm.Get_rank()
        n = self.bounds[rank + 1] - self.bounds[rank]
        assert len(domains["lrs"]) == n >= 1, \
            f"rank {rank} holds {len(domains['lrs'])} subdomains, bounds say {n}"

    def step(self, step, t, domains):
        if step == 0 or step % self.every:
            return domains
        t0 = perf_counter()
        rank, p = self.comm.Get_rank(), self.comm.Get_size()
        d = {k: list(v) for k, v in domains.items()}
        Nmu = d["grids"][0].Nmu
        start = list(self.bounds)

        # 1) global state, calibrate the cost model with the last interval
        if self.calibrate:
            self._calibrate(d, step)
        cost = self.cost_fn()  # None: plain model in rebalance_split
        lw = list(self._local_weights(d))
        w, Nx, r = self._gather(lw, d)
        if not self.layout:
            self.layout.append((0.0, Nx.tolist(), list(self.bounds)))

        # 2) split on the owner, children weights from the parent's weight
        todo = plan_splits(w, Nx, r, p, Nmu, self.eps, self.min_size,
                           max_new=min(self.max_splits, self.max_domains - len(w)),
                           min_gain=self.min_gain, cost=cost)
        lo, hi = self.bounds[rank], self.bounds[rank + 1]
        for g in reversed(todo):  # right to left: the local indices stay valid
            if lo <= g < hi:
                j = g - lo
                split_local(d, j, Nx[g] // 2, self.drop_tol)
                lw[j:j + 1] = [child_weight(lw[j], Nx[g], r[g], d["grids"][c].Nx,
                                            d["rank_hist"][c][-1], Nmu, cost=cost)
                               for c in (j, j + 1)]
        self.splits += [(step, t, int(g), int(Nx[g]), int(r[g])) for g in todo]
        if todo:
            self.bounds = bounds_after_splits(self.bounds, todo)
            self._check_local(d)
            w, Nx, r = self._gather(lw, d)

        # 3) repartition and migrate. Hysteresis min_gain, unless we just split
        # (then the split was planned for exactly this repartition)
        new = balanced_bounds(w, p)
        cur, best = max_block(w, self.bounds), max_block(w, new)
        moved = 0
        if new != self.bounds and (best <= (1 - self.min_gain) * cur
                                   or (todo and best < cur)):
            moved = int(np.sum(owners(self.bounds) != owners(new)))
            d = migrate(self.comm, self.bounds, new, d)
            self.bounds = new

        # 4) merge cheap neighbours on the same rank, not the children of this round.
        # Candidates are planned globally, the owner checks the truncated merged rank
        # (accept_merge), the accepted ones are shared with one allgather.
        pairs = []
        if self.merge_frac > 0:
            cand = plan_merges(w, Nx, r, self.bounds, Nmu, self.merge_frac,
                               protected=children_of(todo))
            lo, hi = self.bounds[rank], self.bounds[rank + 1]
            block, limit = float(w[lo:hi].sum()), max_block(w, self.bounds)
            cap = self.merge_frac * w.sum() / p
            mine = []
            for j in reversed(cand):
                if not lo <= j < hi:
                    continue
                k = j - lo
                lm, gm = merge_domains(d["lrs"][k], d["grids"][k], d["lrs"][k + 1],
                                       d["grids"][k + 1], self.drop_tol)
                w_m = merged_weight(w[j], w[j + 1], Nx[j], r[j], Nx[j + 1], r[j + 1],
                                    lm.r, Nmu, cost=cost)
                if accept_merge(w_m, w[j], w[j + 1], block, limit, cap):
                    merge_local(d, k, merged=(lm, gm))
                    block += w_m - w[j] - w[j + 1]
                    mine.append(j)
            pairs = sorted(j for part in self.comm.allgather(mine) for j in part)
            self.merges += [(step, t, int(j), int(Nx[j]), int(Nx[j + 1]))
                            for j in pairs]
            self.bounds = bounds_after_merges(self.bounds, pairs)
        self._check_local(d)

        if todo or pairs or self.bounds != start:
            self.history.append((t, list(self.bounds)))
            sizes = Nx.tolist()
            for j in reversed(pairs):
                sizes[j:j + 2] = [sizes[j] + sizes[j + 1]]
            self.layout.append((t, sizes, list(self.bounds)))

        self._finish(step, d)
        elapsed = self.comm.allreduce(perf_counter() - t0, op=MPI.MAX)
        self.events.append((step, moved, elapsed))
        return d

    @property
    def n_domains(self) -> int:
        return self.bounds[-1]

    def summary(self) -> dict:
        return {**super().summary(), "mode": "split", "eps": self.eps,
                "calibrate": self.calibrate,
                "drop_tol": self.drop_tol, "min_size": self.min_size,
                "merge_frac": self.merge_frac, "max_domains": self.max_domains,
                "n_domains": self.n_domains,
                "n_splits": len(self.splits), "n_merges": len(self.merges),
                "splits": self.splits, "merges": self.merges, "layout": self.layout}
