r"""
Load balancing by moving the interfaces between neighbouring ranks by whole rows.

Every rank keeps its subdomains (best: one per rank, the cheapest layout, because
every subdomain has a fixed cost of ~0.9 ms per step). To balance, the donor cuts a
slice of rows off its edge subdomain (rebalance_split.split_domain) and sends it to
the neighbour, which glues it to its own edge subdomain (merge_domains):

    rank k:   [ ...... | s rows ]      rank k+1:  [ ........ ]
                         \_______________________^
    rank k:   [ ...... ]               rank k+1:  [ s rows ........ ]

The number of subdomains, the owners, rngs and timers stay the same, only the
geometry changes. How many rows: plan_shifts, from the measured busy times and the
calibrated cost model (cost of one row).

    bal = InterfaceBalancer(comm, bounds, every=50, drop_tol=1e-7)
    local = integrate_mpi(..., balancer=bal)
"""
from time import perf_counter

import numpy as np
from mpi4py import MPI

from DLR_rt.src.d1x1.balancer import Balancer
from DLR_rt.src.d1x1.costmodel import CostModel
from DLR_rt.src.d1x1.rebalance_split import merge_domains, split_domain


def plan_shifts(load, edge, cost, Nmu: int, eps: float = 0.05, damping: float = 0.3,
                max_frac: float = 0.5, min_size: int = 16) -> list[int]:
    """
    Rows to move across every interface k (between rank k and k + 1), + = to the right.

    load: busy seconds per step of every rank. edge[k]: dict of rank k with
    n (subdomains), Nx_first/r_first/w_first and Nx_last/r_last/w_last of its first
    and last subdomain (w = busy seconds per step). cost: costmodel.CostModel (its
    plain fallback works too, only ratios are used).

    The work that has to cross interface k for equal loads is the prefix excess
    T_k = sum_{i <= k} (load_i - mean), exact for a chain. It is converted to rows
    with the cost of one row of the donor's edge subdomain, cost.row_share times its
    measured weight. damping < 1: the receiver's rank may grow and the load moves
    with the solution, without damping the interfaces oscillate (measured on the
    beam: damping 0.7 moved 4.5x more rows than 0.3 and was slower).

    Constraints: the slice needs >= r rows (split_domain), the donor keeps
    >= max(min_size, r) rows, at most max_frac of it moves per round, and the merged
    rank r_donor + r_receiver must fit into Nmu. Nothing moves if the largest load is
    below (1 + eps) * mean.
    """
    load = np.asarray(load, dtype=float)
    p = len(load)
    rows = [0] * (p - 1)
    if load.max() <= (1 + eps) * load.mean():
        return rows
    T = np.cumsum(load - load.mean())[:-1]
    for k, Tk in enumerate(T):
        donor, side, recv, rside = (k, "last", k + 1, "first") if Tk > 0 else \
                                   (k + 1, "first", k, "last")
        e = edge[donor]
        Nx, r, w = e[f"Nx_{side}"], e[f"r_{side}"], e[f"w_{side}"]
        per_row = w * cost.row_share(Nx, r)
        s = int(damping * abs(Tk) / per_row) if per_row > 0 else 0
        s = min(s, int(max_frac * Nx), Nx - max(min_size, r))
        if s < max(r, 2) or r + edge[recv][f"r_{rside}"] > Nmu:
            s = 0
        rows[k] = s if Tk > 0 else -s
    # a single subdomain that gives on both sides has to keep min_size rows
    for k in range(1, p - 1):
        e = edge[k]
        give_l, give_r = max(0, -rows[k - 1]), max(0, rows[k])
        if e["n"] == 1 and give_l and give_r and \
                e["Nx_first"] - give_l - give_r < max(min_size, e["r_first"]):
            rows[k] = 0  # keep the left one, the next round does the rest
    return rows


def apply_shifts(comm, d: dict, rows: list[int], drop_tol: float | None) -> dict:
    """
    Move the rows: the donor splits its edge subdomain, the slice goes to the
    neighbour (one alltoall, only neighbours get something), which merges it.

    d: the per-domain lists of this rank (as in integrate_mpi), changed in place
    and returned. rank_hist: the last entry (current time) is the new rank.
    """
    rank, p = comm.Get_rank(), comm.Get_size()
    send = [[] for _ in range(p)]
    if rank < p - 1 and rows[rank] > 0:  # give to the right: last subdomain
        g = d["grids"][-1]
        (keep, gk), piece = split_domain(d["lrs"][-1], g, g.Nx - rows[rank], drop_tol)
        d["lrs"][-1], d["grids"][-1] = keep, gk
        send[rank + 1].append(("from_left", *piece))
    if rank > 0 and rows[rank - 1] < 0:  # give to the left: first subdomain
        piece, (keep, gk) = split_domain(d["lrs"][0], d["grids"][0], -rows[rank - 1],
                                         drop_tol)
        d["lrs"][0], d["grids"][0] = keep, gk
        send[rank - 1].append(("from_right", *piece))
    for side, lr, g in (x for part in comm.alltoall(send) for x in part):
        if side == "from_left":  # in front of my first subdomain
            d["lrs"][0], d["grids"][0] = merge_domains(lr, g, d["lrs"][0],
                                                       d["grids"][0], drop_tol)
        else:                    # behind my last subdomain
            d["lrs"][-1], d["grids"][-1] = merge_domains(d["lrs"][-1], d["grids"][-1],
                                                         lr, g, drop_tol)
    for h, lr in zip(d["rank_hist"], d["lrs"]):
        h[-1] = lr.r
    return d


def sizes_after_shifts(sizes: list[int], bounds: list[int], rows: list[int]):
    """Grid points of every global subdomain after the shifts (no communication)."""
    sizes = list(sizes)
    for k, s in enumerate(rows):
        sizes[bounds[k + 1] - 1] -= s
        sizes[bounds[k + 1]] += s
    return sizes


class InterfaceBalancer(Balancer):
    """
    Keeps the subdomains and their owners, moves the interfaces between the ranks.

    Every `every` steps, collectively: measure the busy time per step of every
    subdomain since the last rebalance and refit the calibrated cost model with it
    (Balancer._calibrate), gather the loads and edge subdomains of all ranks, plan
    the row transfers across all interfaces (plan_shifts) and move them
    (apply_shifts). Always measured weights. Not bit-identical to serial (the
    geometry changes, truncation with drop_tol), like SplitBalancer.

    Parameters (plus every, min_gain of Balancer; min_gain is not used)
    ----------
    eps : float
        Tolerated imbalance, nothing moves below (1 + eps) * mean load.
    damping : float
        Fraction of the computed transfer that is moved per round.
    max_frac : float
        At most this fraction of an edge subdomain moves per round.
    min_size : int
        Grid points a donor keeps at least (and at least its rank).
    drop_tol : float or None
        Truncation of the slices and the glued subdomains, None = exact.
    calibrate : bool
        Cost of a row from the calibrated cost model; False: plain model.
    """

    def __init__(self, comm, bounds, every: int = 10, eps: float = 0.05,
                 damping: float = 0.3, max_frac: float = 0.5, min_size: int = 16,
                 drop_tol: float | None = 1e-6, calibrate: bool = True, **kw):
        kw.pop("weights", None)  # always measured
        super().__init__(comm, bounds, every=every, weights="measured", **kw)
        assert eps >= 0 and 0 < damping <= 1 and 0 < max_frac < 1
        self.eps, self.damping, self.max_frac = eps, damping, max_frac
        self.min_size, self.drop_tol, self.calibrate = min_size, drop_tol, calibrate
        self.shifts = []  # (step, t, interface k, rows; + = from rank k to k + 1)
        self.layout = []  # (t, Nx of every subdomain, bounds) after every change
        self.loads = []   # (t, busy seconds per step of every rank) per rebalance

    def step(self, step, t, domains):
        if step == 0 or step % self.every:
            return domains
        t0 = perf_counter()
        d = {k: list(v) for k, v in domains.items()}
        Nmu = d["grids"][0].Nmu
        if self.calibrate:
            w = self._calibrate(d, step)
        else:
            w = self._busy(d["timers"]) / max(1, step - self._step0)
        cost = self.cost_fn() or CostModel(Nmu)  # unfitted: plain model ratios

        sizes = [g.Nx for g in d["grids"]]
        mine = dict(load=float(w.sum()), sizes=sizes,
                    edge=dict(n=len(sizes), Nx_first=sizes[0], Nx_last=sizes[-1],
                              r_first=d["lrs"][0].r, r_last=d["lrs"][-1].r,
                              w_first=float(w[0]), w_last=float(w[-1])))
        allr = self.comm.allgather(mine)
        load = [x["load"] for x in allr]
        rows = plan_shifts(load, [x["edge"] for x in allr], cost, Nmu, self.eps,
                           self.damping, self.max_frac, self.min_size)
        if any(rows):
            d = apply_shifts(self.comm, d, rows, self.drop_tol)

        sizes = [s for x in allr for s in x["sizes"]]
        if not self.layout:
            self.layout.append((0.0, sizes, list(self.bounds)))
        if any(rows):
            self.shifts += [(step, t, k, int(s)) for k, s in enumerate(rows) if s]
            self.layout.append((t, sizes_after_shifts(sizes, self.bounds, rows),
                                list(self.bounds)))
        self.loads.append((t, load))

        self._finish(step, d)
        elapsed = self.comm.allreduce(perf_counter() - t0, op=MPI.MAX)
        self.events.append((step, 0, elapsed))  # 0 subdomains migrated
        return d

    @property
    def n_domains(self) -> int:
        return self.bounds[-1]

    def summary(self) -> dict:
        return {**super().summary(), "mode": "shift", "eps": self.eps,
                "damping": self.damping, "max_frac": self.max_frac,
                "min_size": self.min_size, "drop_tol": self.drop_tol,
                "calibrate": self.calibrate, "n_domains": self.n_domains,
                "n_shifts": len(self.shifts),
                "rows_moved": int(sum(abs(s[3]) for s in self.shifts)),
                "shifts": self.shifts, "layout": self.layout, "loads": self.loads}
